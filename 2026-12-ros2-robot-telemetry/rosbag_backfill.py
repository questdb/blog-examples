#!/usr/bin/env python3
"""Fill a robot's telemetry gaps in QuestDB from its rosbag recording.

On the rosbridge path, a robot that drops off the network can't send its
telemetry to the central ingester, and rosbridge doesn't keep it for later.
The robot can: launched with record_bag:=true, it also records /odom, /imu
and /battery to rosbag files on its own disk, split every 30 seconds.

Once the robot is back, copy its finished bag files to wherever this script
runs (it needs no ROS) and run it:

    pip install -r requirements.txt
    python rosbag_backfill.py --robot-id robot_02 --bag-dir ./bags/robot-02

The script asks QuestDB where the robot's IMU rows have gaps during the
recorded period, then writes only the messages that fall in those gaps,
reading the files in recording order so QuestDB receives every gap's rows
in timestamp order. Rows carry their ROS header stamp and the tables
deduplicate on (ts, robot_id), so running it twice is harmless.
"""

import argparse
import glob
import os

import questdb
from mcap.exceptions import McapError
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from questdb import TimestampNanos

from rosbridge_ingest import RosbridgeIngest

PLAIN = (int, float, str, bytes, bool)


class Fields:
    """Lets a decoded bag message be read like rosbridge's JSON: msg["header"]["stamp"]."""

    def __init__(self, obj):
        self.obj = obj

    def __getitem__(self, key):
        value = getattr(self.obj, key)
        return value if isinstance(value, PLAIN) else Fields(value)


def recording_order(path):
    """rosbag2_2026_12_01-11_47_09/rosbag2_2026_12_01-11_47_09_10.mcap ->
    ("rosbag2_2026_12_01-11_47_09", 10). Sorting by text would put _10 before _2."""
    folder = os.path.basename(os.path.dirname(path))
    return folder, int(os.path.splitext(path)[0].rpartition("_")[2])


def finished_bags(bag_dir):
    """(path, first_ns, last_ns) for every bag file the recorder has closed."""
    bags = []
    for path in sorted(glob.glob(os.path.join(bag_dir, "**", "*.mcap"), recursive=True), key=recording_order):
        with open(path, "rb") as f:
            try:
                stats = make_reader(f).get_summary().statistics
            except (McapError, AttributeError):
                print(f"{path}: still being recorded, skipped", flush=True)
                continue
        if stats and stats.message_count:
            bags.append((path, stats.message_start_time, stats.message_end_time))
    return bags


def find_gaps(db, table, robot_id, start, end, min_gap_ms):
    """Periods in [start, end] with no rows for this robot, as (after_ns, before_ns)."""
    sql = f"""
        SELECT prev_ts::long, ts::long FROM (
            SELECT ts, lag(ts) OVER (ORDER BY ts) prev_ts
            FROM {table}
            WHERE robot_id = $1 AND ts >= $2 AND ts <= $3
        ) WHERE datediff('T', prev_ts, ts) > $4
    """
    binds = [robot_id, TimestampNanos(start), TimestampNanos(end), min_gap_ms]
    gaps = [(a, b) for a, b in db.query(sql, binds).iter_rows()]
    first, last = next(db.query(
        f"SELECT min(ts)::long, max(ts)::long FROM {table} "
        "WHERE robot_id = $1 AND ts >= $2 AND ts <= $3",
        binds[:3]).iter_rows())
    if first is None:
        return [(start - 1, end + 1)]  # nothing at all for this robot
    min_gap_ns = min_gap_ms * 1_000_000
    if first - start > min_gap_ns:
        gaps.insert(0, (start - 1, first))
    if end - last > min_gap_ns:
        gaps.append((last, end + 1))
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--bag-dir", required=True, help="the robot's bag folders, copied off the robot")
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;"),
        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;)",
    )
    parser.add_argument("--table-prefix", default="robot_")
    parser.add_argument(
        "--min-gap-ms",
        type=int,
        default=1000,
        help="a stretch with no IMU rows longer than this counts as a gap (default: 1000; IMU runs at 100 Hz)",
    )
    args = parser.parse_args()

    bags = finished_bags(args.bag_dir)
    if not bags:
        print("No finished bag files found", flush=True)
        return
    start, end = bags[0][1], bags[-1][2]

    with questdb.connect(args.conf, auto_flush="off") as db, db.sender() as sender:
        gaps = find_gaps(db, f"{args.table_prefix}imu", args.robot_id, start, end, args.min_gap_ms)
        for after, before in gaps:
            print(f"gap: {(before - after) / 1e9:.1f} s with no rows", flush=True)
        if not gaps:
            print(f"No gaps for {args.robot_id} in the recorded period", flush=True)
            return

        ingest = RosbridgeIngest(sender, args.table_prefix)
        handlers = {"/odom": ingest.on_odom, "/imu": ingest.on_imu, "/battery": ingest.on_battery}
        for path, first, last in bags:
            if not any(first <= before and last >= after for after, before in gaps):
                continue  # this file has no message from any gap
            with open(path, "rb") as f:
                reader = make_reader(f, decoder_factories=[DecoderFactory()])
                for _schema, channel, _message, msg in reader.iter_decoded_messages(topics=list(handlers)):
                    stamp = msg.header.stamp
                    ts = stamp.sec * 1_000_000_000 + stamp.nanosec
                    if any(after < ts < before for after, before in gaps):
                        handlers[channel.topic](args.robot_id, Fields(msg))
            sender.flush()  # one commit per table for each file
            print(f"{os.path.basename(path)}: {ingest.rows} rows written so far", flush=True)
    print(f"Backfilled {ingest.rows} rows for {args.robot_id}", flush=True)


if __name__ == "__main__":
    main()
