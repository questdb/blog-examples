#!/usr/bin/env python3
"""ROS 2 node that runs on a robot and writes its telemetry to QuestDB.

The node joins the robot's ROS graph like any other subscriber, so messages
arrive as typed Python objects from DDS, with no JSON in between. It
subscribes to /odom, /imu and /battery and writes every message as one row
over QWP, timestamped with its ROS header stamp.

The QuestDB client keeps rows it has sent until QuestDB acknowledges them, so
when the robot loses its network it keeps collecting, and sends the backlog
when the connection comes back. With `sf_dir` in the connect string, that
backlog is kept on disk and survives a restart of this node.
"""

import argparse
import os
import time

import questdb
import rclpy
from nav_msgs.msg import Odometry
from questdb import TimestampNanos
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, Imu

from tables import POWER_SUPPLY_STATUS, yaw_from_quaternion


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class NativeIngest(Node):
    def __init__(self, sender, robot_id, prefix, flush_interval):
        super().__init__("questdb_ingest")
        self.sender = sender
        self.robot_id = robot_id
        self.prefix = prefix
        self.rows = 0
        self.rows_at_last_report = 0
        self.create_subscription(Odometry, "/odom", self.on_odom, 100)
        self.create_subscription(Imu, "/imu", self.on_imu, 100)
        self.create_subscription(BatteryState, "/battery", self.on_battery, 100)
        # Send the rows collected so far once per interval. Each flush becomes
        # one commit per table, and QuestDB prefers fewer, bigger commits to
        # many small ones. All callbacks and timers run on one thread, so the
        # sender is never used concurrently.
        self.create_timer(flush_interval, self.sender.flush)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"Writing /odom, /imu and /battery for {robot_id}")

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.sender.row(
            f"{self.prefix}odom",
            symbols={"robot_id": self.robot_id},
            columns={
                "x": msg.pose.pose.position.x,
                "y": msg.pose.pose.position.y,
                "yaw": yaw_from_quaternion(q.x, q.y, q.z, q.w),
                "linear_vel": msg.twist.twist.linear.x,
                "angular_vel": msg.twist.twist.angular.z,
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg.header)),
        )
        self.rows += 1

    def on_imu(self, msg):
        a, g = msg.linear_acceleration, msg.angular_velocity
        self.sender.row(
            f"{self.prefix}imu",
            symbols={"robot_id": self.robot_id},
            columns={
                "accel_x": a.x,
                "accel_y": a.y,
                "accel_z": a.z,
                "gyro_x": g.x,
                "gyro_y": g.y,
                "gyro_z": g.z,
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg.header)),
        )
        self.rows += 1

    def on_battery(self, msg):
        self.sender.row(
            f"{self.prefix}battery",
            symbols={
                "robot_id": self.robot_id,
                "status": POWER_SUPPLY_STATUS.get(msg.power_supply_status, "unknown"),
            },
            columns={
                "voltage": msg.voltage,
                "current": msg.current,
                "percentage": msg.percentage,
                "temperature": msg.temperature,
                "received_at": TimestampNanos(time.time_ns()),
            },
            at=TimestampNanos(stamp_ns(msg.header)),
        )
        self.rows += 1

    def report(self):
        rate = (self.rows - self.rows_at_last_report) / 10.0
        self.rows_at_last_report = self.rows
        self.get_logger().info(f"{self.rows} rows received, {rate:.0f} rows/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-id", default=os.environ.get("ROBOT_ID", "robot_01"))
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;lazy_connect=on;"),
        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;lazy_connect=on;)",
    )
    parser.add_argument("--table-prefix", default="robot_")
    parser.add_argument(
        "--flush-interval",
        type=float,
        default=1.0,
        help="seconds between flushes, so between commits (default: 1.0)",
    )
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    # One connection for the life of the process. Rows are buffered and sent
    # in batches on our timer only: the client's own flushing, by time and by
    # row count, is switched off.
    with questdb.connect(args.conf, auto_flush="off") as db:
        with db.sender() as sender:
            node = NativeIngest(sender, args.robot_id, args.table_prefix, args.flush_interval)
            try:
                rclpy.spin(node)
            except KeyboardInterrupt:
                pass
            finally:
                node.destroy_node()
                rclpy.try_shutdown()


if __name__ == "__main__":
    main()
