"""QuestDB tables for the robot cell example.

One table per source, each shaped like the data that source produces:

- palletizer: MQTT messages from the palletizing arm. Each message is a
  whole reading, so one message is one row. Its joint positions and motor
  temperatures come as arrays, one value per axis, stored as DOUBLE[].
- robot_nodes: OPC UA data changes from the machine-tending arm. OPC UA
  reports one variable at a time, so this is a narrow table: one row per
  change, keyed by robot, component (Axis3, Motor3, ...) and variable.
- arm_state: RTDE samples from the Universal Robots arm. Joint values come
  as arrays of six, one per joint, and are stored as DOUBLE[] columns.

Every table deduplicates on its timestamp and the keys that identify a
reading. MQTT at QoS 1, a replayed Iggy batch and a reconnecting client can
all deliver the same reading twice, and DEDUP keeps one copy.

Run this once before the adapters start:

    python3 tables.py --conf "ws::addr=localhost:9000;"
"""

import argparse
import os
import time

DDL = [
    """
    CREATE TABLE IF NOT EXISTS palletizer (
        ts TIMESTAMP_NS,
        robot_id SYMBOL,
        controller_state SYMBOL,
        op_mode SYMBOL,
        program_state SYMBOL,
        speed_ratio DOUBLE,
        cycle_count DOUBLE,
        layer DOUBLE,
        tcp_speed DOUBLE,
        joint_pos DOUBLE[],
        motor_temp DOUBLE[]
    ) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
    DEDUP SKIP KEYS(ts, robot_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS robot_nodes (
        ts TIMESTAMP_NS,
        robot_id SYMBOL,
        component SYMBOL,
        variable SYMBOL,
        value DOUBLE,
        text VARCHAR,
        quality SYMBOL,
        received_at TIMESTAMP_NS
    ) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
    DEDUP UPSERT KEYS(ts, robot_id, component, variable)
    """,
    """
    CREATE TABLE IF NOT EXISTS arm_state (
        ts TIMESTAMP_NS,
        robot_id SYMBOL,
        robot_mode SYMBOL,
        safety_mode SYMBOL,
        program_running BOOLEAN,
        speed_scaling DOUBLE,
        joint_pos DOUBLE[],
        joint_vel DOUBLE[],
        joint_current DOUBLE[],
        joint_temp DOUBLE[],
        tcp_pose DOUBLE[],
        tcp_force DOUBLE[],
        received_at TIMESTAMP_NS
    ) TIMESTAMP(ts) PARTITION BY DAY TTL 3 DAYS
    DEDUP UPSERT KEYS(ts, robot_id)
    """,
]


def main():
    import questdb

    parser = argparse.ArgumentParser(description="Create the robot cell tables")
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;"),
        help="QuestDB connect string (default: $QDB_CLIENT_CONF or ws::addr=localhost:9000;)",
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
        for ddl in DDL:
            db.execute(ddl)
    print("Tables palletizer, robot_nodes and arm_state are ready", flush=True)


if __name__ == "__main__":
    main()
