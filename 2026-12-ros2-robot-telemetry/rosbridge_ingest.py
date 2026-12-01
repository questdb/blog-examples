#!/usr/bin/env python3
"""Write a fleet's telemetry to QuestDB from rosbridge, with no ROS install.

Each robot runs rosbridge, which serves the robot's ROS graph as JSON over a
WebSocket. This script runs anywhere Python runs (a laptop, a cloud VM, a
container with no ROS in it), connects to every robot's rosbridge,
subscribes to /odom, /imu and /battery, and writes each message to QuestDB
over QWP, timestamped with its ROS header stamp.

    pip install -r requirements.txt
    python rosbridge_ingest.py --robot robot_01=localhost:9091 --robot robot_02=localhost:9092

One process holds one QuestDB connection for the whole fleet. If a robot
drops off the network, the script keeps reconnecting to it, but rosbridge
doesn't buffer: messages published while it was unreachable are not sent
here. Launch the robots with record_bag:=true and rosbag_backfill.py fills
those gaps from the robot's recordings.
"""

import argparse
import os
import signal
import time

import questdb
import roslibpy
from questdb import TimestampNanos
from roslibpy.comm.comm_autobahn import AutobahnRosBridgeClientFactory

from tables import POWER_SUPPLY_STATUS, yaw_from_quaternion

TOPICS = {
    "/odom": "nav_msgs/msg/Odometry",
    "/imu": "sensor_msgs/msg/Imu",
    "/battery": "sensor_msgs/msg/BatteryState",
}


def stamp_ns(msg):
    stamp = msg["header"]["stamp"]
    return stamp["sec"] * 1_000_000_000 + stamp["nanosec"]


def parse_robot(spec):
    """robot_01=host:port -> ("robot_01", "host", port)"""
    robot_id, _, addr = spec.partition("=")
    host, _, port = addr.rpartition(":")
    if not robot_id or not host or not port.isdigit():
        raise argparse.ArgumentTypeError(f"expected robot_id=host:port, got {spec!r}")
    return robot_id, host, int(port)


class RosbridgeIngest:
    """Turns rosbridge messages into QuestDB rows.

    roslibpy delivers every robot's messages on one network thread, one
    message at a time, and flush() below runs on that same thread, so the
    sender is never used concurrently.
    """

    def __init__(self, sender, prefix):
        self.sender = sender
        self.prefix = prefix
        self.rows = 0

    def on_odom(self, robot_id, msg):
        pose, twist = msg["pose"]["pose"], msg["twist"]["twist"]
        q = pose["orientation"]
        self.sender.row(
            f"{self.prefix}odom",
            symbols={"robot_id": robot_id},
            columns={
                "x": float(pose["position"]["x"]),
                "y": float(pose["position"]["y"]),
                "yaw": yaw_from_quaternion(q["x"], q["y"], q["z"], q["w"]),
                "linear_vel": float(twist["linear"]["x"]),
                "angular_vel": float(twist["angular"]["z"]),
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg)),
        )
        self.rows += 1

    def on_imu(self, robot_id, msg):
        a, g = msg["linear_acceleration"], msg["angular_velocity"]
        self.sender.row(
            f"{self.prefix}imu",
            symbols={"robot_id": robot_id},
            columns={
                "accel_x": float(a["x"]),
                "accel_y": float(a["y"]),
                "accel_z": float(a["z"]),
                "gyro_x": float(g["x"]),
                "gyro_y": float(g["y"]),
                "gyro_z": float(g["z"]),
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg)),
        )
        self.rows += 1

    def on_battery(self, robot_id, msg):
        self.sender.row(
            f"{self.prefix}battery",
            symbols={
                "robot_id": robot_id,
                "status": POWER_SUPPLY_STATUS.get(msg["power_supply_status"], "unknown"),
            },
            columns={
                "voltage": float(msg["voltage"]),
                "current": float(msg["current"]),
                "percentage": float(msg["percentage"]),
                "temperature": float(msg["temperature"]),
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg)),
        )
        self.rows += 1

    def subscribe(self, ros, robot_id):
        handlers = {"/odom": self.on_odom, "/imu": self.on_imu, "/battery": self.on_battery}
        topics = []
        for name, type_name in TOPICS.items():
            topic = roslibpy.Topic(ros, name, type_name, queue_length=100)
            topic.subscribe(lambda msg, h=handlers[name]: h(robot_id, msg))
            topics.append(topic)
        return topics

    def flush_periodically(self, ros, interval):
        # Send the rows collected so far once per interval. Each flush becomes
        # one commit per table, and QuestDB prefers fewer, bigger commits to
        # many small ones.
        self.sender.flush()
        ros.call_later(interval, lambda: self.flush_periodically(ros, interval))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--robot",
        action="append",
        type=parse_robot,
        help="robot_id=host:port of a robot's rosbridge; repeat for every robot "
        "(default: $ROBOTS, a comma-separated list)",
    )
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;"),
        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;)",
    )
    parser.add_argument("--table-prefix", default="robot_")
    parser.add_argument(
        "--flush-interval",
        type=float,
        default=1.0,
        help="seconds between flushes, so between commits (default: 1.0)",
    )
    args = parser.parse_args()
    robots = args.robot or [parse_robot(s) for s in os.environ.get("ROBOTS", "").split(",") if s]
    if not robots:
        parser.error("give at least one --robot, or set $ROBOTS")

    # Retry a lost robot every few seconds, not up to once an hour (the default)
    AutobahnRosBridgeClientFactory.set_max_delay(5)
    # Treat `docker stop` like Ctrl+C, so buffered rows are sent before exit
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    # Rows are sent in batches on our timer only: the client's own flushing, by
    # time and by row count, is switched off. With many robots, the default
    # row-count trigger would otherwise commit several times a second.
    with questdb.connect(args.conf, auto_flush="off") as db, db.sender() as sender:
        ingest = RosbridgeIngest(sender, args.table_prefix)
        connections = {}
        for robot_id, host, port in robots:
            ros = roslibpy.Ros(host=host, port=port)
            ros.on_ready(lambda r=robot_id, h=host, p=port: print(f"{r}: connected to ws://{h}:{p}", flush=True))
            ros.on("close", lambda _proto, r=robot_id: print(f"{r}: connection lost, retrying", flush=True))
            ingest.subscribe(ros, robot_id)  # sent once the connection is up, and again after every reconnect
            ros.connect()
            connections[robot_id] = ros
        # Start roslibpy's network thread, shared by every connection, without
        # waiting for any robot to answer: some may be offline right now.
        first = next(iter(connections.values()))
        first.factory.manager.run()
        first.call_later(args.flush_interval, lambda: ingest.flush_periodically(first, args.flush_interval))

        last_rows, last_report = 0, time.monotonic()
        try:
            while True:
                time.sleep(10)
                now = time.monotonic()
                up = sum(ros.is_connected for ros in connections.values())
                rate = (ingest.rows - last_rows) / (now - last_report)
                print(f"{up}/{len(connections)} robots connected, {ingest.rows} rows, {rate:.0f} rows/s", flush=True)
                last_rows, last_report = ingest.rows, now
        except KeyboardInterrupt:
            pass
        finally:
            first.terminate()


if __name__ == "__main__":
    main()
