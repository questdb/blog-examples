"""Create the QuestDB tables before anything writes to them.

scada_history has the columns FUXA expects, so FUXA uses it as is. Creating it
ourselves lets us pick what FUXA's own CREATE TABLE does not: DOUBLE values
instead of 32-bit FLOAT, VARCHAR instead of the legacy STRING type, and a
retention period, so an edge box with a small disk never fills up with old
history.

The t101_* tables are for the two other ingestion routes, one wide row per
poll. DEDUP makes a resent row replace the original instead of doubling it.
"""

import os

import questdb

RETENTION = os.environ.get("HISTORY_TTL", "30 DAYS")

DDL = [
    f"""
    CREATE TABLE IF NOT EXISTS scada_history (
        timestamp TIMESTAMP,
        tag_id SYMBOL,
        number_value DOUBLE,
        string_value VARCHAR,
        device_id SYMBOL,
        device_name VARCHAR,
        uns_path SYMBOL,
        tag_name SYMBOL
    ) TIMESTAMP(timestamp) PARTITION BY DAY TTL {RETENTION}
    """,
]

for route in ("adapter", "nodered"):
    DDL.append(f"""
    CREATE TABLE IF NOT EXISTS t101_{route} (
        ts TIMESTAMP,
        level DOUBLE,
        inflow DOUBLE,
        outflow DOUBLE,
        motor_current DOUBLE,
        pump_running BOOLEAN,
        pump_tripped BOOLEAN,
        level_hh BOOLEAN,
        state INT,
        alarm_word INT,
        pump_starts INT
    ) TIMESTAMP(ts) PARTITION BY DAY TTL {RETENTION}
    DEDUP UPSERT KEYS(ts)
    """)


def main():
    conf = os.environ.get("QDB_CLIENT_CONF", "ws::addr=questdb:9000;")
    with questdb.connect(conf) as db:
        for ddl in DDL:
            db.execute(ddl)
    print(f"tables ready (retention {RETENTION})")


if __name__ == "__main__":
    main()
