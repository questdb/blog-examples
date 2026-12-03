"""Synthetic robot telemetry, to find how much a QuestDB server can ingest.

Writes the same three tables as the ROS 2 example, at the same rates per
robot: 100 Hz IMU, 20 Hz odometry and 1 Hz battery, each robot with its own
clock offset, so rows from different robots interleave as they do in a real
fleet. Each flush sends the data since the previous one and commits it. No
ROS is involved, so the fleet can be far bigger than real simulated robots
allow.

Two shapes of writer:

    --mode robots    every robot is its own connection, flushing once a
                     second (or every --flush-interval seconds), like the
                     native ingester on every robot
    --mode central   a few writers, each flushing one second of data for
                     its share of the fleet in one go, like a central
                     ingester or gateway

Every flush is one commit to each of the three tables.

Examples:

    python load_test.py --mode central --robots 20000 --workers 4
    python load_test.py --mode robots --robots 250 --workers 8
    python load_test.py --mode robots --robots 1000 --workers 32 --flush-interval 10

Every writer prints, once a second, how far behind real time it is. If that
number keeps growing, the writer, or the server behind it, can't keep up.
Tables are created if they don't exist, with the prefix from --table-prefix
(default load_), so the test never mixes with the robot_ tables.
"""

import argparse
import heapq
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import questdb
from questdb import TimestampNanos

from tables import create_tables

SEC = 1_000_000_000
BATTERY_STATUSES = ["discharging", "charging", "full"]
IMU_COLS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
ODOM_COLS = ["x", "y", "yaw", "linear_vel", "angular_vel"]
BATTERY_COLS = ["voltage", "current", "percentage", "temperature"]


def robot_ids(n, first=0):
    return [f"robot_{i:05d}" for i in range(first, first + n)]


def sleep_until(ns):
    delay = (ns - time.time_ns()) / 1e9
    if delay > 0:
        time.sleep(delay)


def report(worker, due_ns):
    print(f"writer {worker}: {(time.time_ns() - due_ns) / 1e6:.0f} ms behind", flush=True)


def robots_writer(conf, prefix, ids, duration, worker, interval):
    """One connection per robot, each flushing its own data every `interval` seconds.

    Every flush is one commit to each of the three tables. Each robot flushes
    at its own random phase within the interval, as robots that booted at
    different times would, so flushes are spread over time instead of
    arriving in a burst at the top of every second.
    """
    rng = np.random.default_rng(worker)
    period = interval * SEC
    first = (time.time_ns() // SEC + 1) * SEC
    robots, due = [], []
    for i, robot_id in enumerate(ids):
        db = questdb.connect(conf, auto_flush="off")
        offset = int(rng.integers(0, 10_000_000))  # each robot's clock is a little off
        robots.append((robot_id, offset, db, db.sender()))
        due.append((first + int(rng.integers(0, period)), i))  # this robot's flush phase
    heapq.heapify(due)
    end = time.time_ns() + duration * SEC
    worst, next_report = 0, first + SEC
    try:
        while due[0][0] < end:
            at, i = heapq.heappop(due)
            sleep_until(at)
            robot_id, offset, _db, sender = robots[i]
            start = at - period  # the interval that just ended for this robot
            now = TimestampNanos(time.time_ns())
            robot = {"robot_id": robot_id}
            imu = rng.normal(0, 0.1, (100 * interval, 6)).tolist()
            for k in range(100 * interval):
                columns = dict(zip(IMU_COLS, imu[k]))
                columns["accel_z"] += 9.81
                columns["received_at"] = now
                sender.row(f"{prefix}imu", symbols=robot, columns=columns,
                           at=TimestampNanos(start + offset + k * 10_000_000))
            odom = rng.normal(0, 1, (20 * interval, 5)).tolist()
            for k in range(20 * interval):
                columns = dict(zip(ODOM_COLS, odom[k]))
                columns["received_at"] = now
                sender.row(f"{prefix}odom", symbols=robot, columns=columns,
                           at=TimestampNanos(start + offset + k * 50_000_000))
            for k in range(interval):
                sender.row(f"{prefix}battery", symbols={**robot, "status": "discharging"},
                           columns={"voltage": 24.0, "current": 4.0, "percentage": 0.8,
                                    "temperature": 30.0, "received_at": now},
                           at=TimestampNanos(start + offset + k * SEC))
            sender.flush()  # one commit per table for this robot
            worst = max(worst, time.time_ns() - at)
            heapq.heappush(due, (at + period, i))
            if time.time_ns() >= next_report:
                # How late this writer's slowest flush in the last second finished
                print(f"writer {worker}: {worst / 1e6:.0f} ms behind", flush=True)
                worst, next_report = 0, next_report + SEC
    finally:
        for _id, _offset, db, sender in robots:
            sender.close()
            db.close()


def frame(start, offsets, codes, names, hz, rng, cols, now_ns, extra=None):
    """One second of one message type for every robot of a writer, in timestamp order."""
    n = len(offsets)
    ts = (start + offsets[:, None] + np.arange(hz)[None, :] * (SEC // hz)).ravel()
    order = np.argsort(ts, kind="stable")
    data = {
        "ts": pd.to_datetime(ts[order], unit="ns"),
        "robot_id": pd.Categorical.from_codes(np.repeat(codes, hz)[order], categories=names),
    }
    values = rng.normal(0, 1, (n * hz, len(cols)))
    for i, col in enumerate(cols):
        data[col] = values[:, i]
    if extra:
        data.update(extra(n * hz))
    data["received_at"] = pd.to_datetime(np.full(n * hz, now_ns), unit="ns")
    return pd.DataFrame(data)


def central_writer(conf, prefix, ids, duration, worker, _interval):
    """One connection for a share of the fleet, committing one second at a time."""
    rng = np.random.default_rng(worker)
    names = pd.Index(ids)
    codes = np.arange(len(ids))
    offsets = rng.integers(0, 10_000_000, len(ids))

    def status(rows):
        return {"status": pd.Categorical.from_codes(np.zeros(rows, dtype=int), categories=BATTERY_STATUSES)}

    end = time.time_ns() + duration * SEC
    due = (time.time_ns() // SEC + 1) * SEC
    with questdb.connect(conf, auto_flush="off") as db:
        while due < end:
            sleep_until(due)
            start, now = due - SEC, time.time_ns()
            # dataframe() returns once QuestDB has committed the rows
            db.dataframe(frame(start, offsets, codes, names, 100, rng, IMU_COLS, now),
                         table_name=f"{prefix}imu", symbols=["robot_id"], at="ts")
            db.dataframe(frame(start, offsets, codes, names, 20, rng, ODOM_COLS, now),
                         table_name=f"{prefix}odom", symbols=["robot_id"], at="ts")
            db.dataframe(frame(start, offsets, codes, names, 1, rng, BATTERY_COLS, now, status),
                         table_name=f"{prefix}battery", symbols=["robot_id", "status"], at="ts")
            report(worker, due)
            due += SEC


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["robots", "central"], required=True)
    parser.add_argument("--robots", type=int, required=True, help="size of the simulated fleet")
    parser.add_argument("--workers", type=int, default=4,
                        help="writer processes; the fleet is split evenly between them (default: 4)")
    parser.add_argument("--duration", type=int, default=120, help="seconds to run (default: 120)")
    parser.add_argument("--conf", default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;"),
                        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;)")
    parser.add_argument("--table-prefix", default="load_", help="table name prefix (default: load_)")
    parser.add_argument("--flush-interval", type=int, default=1,
                        help="--mode robots only: seconds between each robot's flushes (default: 1)")
    parser.add_argument("--first-robot", type=int, default=0,
                        help="number of the first robot, to split one fleet across several "
                             "load generators (default: 0)")
    args = parser.parse_args()
    if args.flush_interval < 1:
        parser.error("--flush-interval must be at least 1")
    if args.mode == "central" and args.flush_interval != 1:
        parser.error("--flush-interval only applies to --mode robots")

    with questdb.connect(args.conf) as db:
        create_tables(db, args.table_prefix)
    per_robot = 121
    commits = args.robots * 3 // args.flush_interval if args.mode == "robots" else args.workers * 3
    print(f"{args.robots} robots, {args.robots * per_robot:,} rows per second, "
          f"{args.workers} {args.mode} writer processes, about {commits:,} commits per second",
          flush=True)

    ids = robot_ids(args.robots, args.first_robot)
    writer = robots_writer if args.mode == "robots" else central_writer
    procs = [mp.Process(target=writer, args=(args.conf, args.table_prefix, ids[w::args.workers],
                                             args.duration, w, args.flush_interval))
             for w in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
