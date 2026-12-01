"""QuestDB tables for the robot telemetry example.

Both ingesters (the native ROS 2 node on each robot and the central rosbridge
client) write the same three tables, one per ROS message type. Every table
uses the ROS header stamp as its designated timestamp and deduplicates on
(ts, robot_id), so replaying a rosbag, or resending a backlog after a network
drop, never writes the same reading twice.

Run this once, before the robots start, to create the tables:

    python3 tables.py --conf "ws::addr=localhost:9000;"

The robots only write rows, so they never need permission to create tables.
"""

import argparse
import math
import os
import time

DDL = {
    "odom": """
        CREATE TABLE IF NOT EXISTS {prefix}odom (
            ts TIMESTAMP_NS,
            robot_id SYMBOL,
            x DOUBLE,
            y DOUBLE,
            yaw DOUBLE,
            linear_vel DOUBLE,
            angular_vel DOUBLE,
            received_at TIMESTAMP_NS
        ) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
        DEDUP UPSERT KEYS(ts, robot_id)
    """,
    "imu": """
        CREATE TABLE IF NOT EXISTS {prefix}imu (
            ts TIMESTAMP_NS,
            robot_id SYMBOL,
            accel_x DOUBLE,
            accel_y DOUBLE,
            accel_z DOUBLE,
            gyro_x DOUBLE,
            gyro_y DOUBLE,
            gyro_z DOUBLE,
            received_at TIMESTAMP_NS
        ) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
        DEDUP UPSERT KEYS(ts, robot_id)
    """,
    "battery": """
        CREATE TABLE IF NOT EXISTS {prefix}battery (
            ts TIMESTAMP_NS,
            robot_id SYMBOL,
            status SYMBOL,
            voltage DOUBLE,
            current DOUBLE,
            percentage DOUBLE,
            temperature DOUBLE,
            received_at TIMESTAMP_NS
        ) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
        DEDUP UPSERT KEYS(ts, robot_id)
    """,
}

# sensor_msgs/BatteryState.power_supply_status values
POWER_SUPPLY_STATUS = {
    0: "unknown",
    1: "charging",
    2: "discharging",
    3: "not_charging",
    4: "full",
}


def create_tables(db, prefix):
    for ddl in DDL.values():
        db.execute(ddl.format(prefix=prefix))


def yaw_from_quaternion(x, y, z, w):
    """Heading in radians from a ROS orientation quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main():
    import questdb

    parser = argparse.ArgumentParser(description="Create the robot telemetry tables")
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;"),
        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;)",
    )
    parser.add_argument(
        "--table-prefix",
        action="append",
        help="table name prefix; repeat for several sets of tables (default: robot_)",
    )
    args = parser.parse_args()
    # QuestDB may still be starting, so retry for up to a minute
    for attempt in range(60):
        try:
            db = questdb.connect(args.conf)
            break
        except questdb.QuestDBError as e:
            if attempt == 59:
                raise
            print(f"Waiting for QuestDB: {e}", flush=True)
            time.sleep(1)
    with db:
        for prefix in args.table_prefix or ["robot_"]:
            create_tables(db, prefix)
            print(f"Tables {prefix}odom, {prefix}imu and {prefix}battery are ready", flush=True)


if __name__ == "__main__":
    main()
