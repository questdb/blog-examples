"""Find holes in the history of each ingestion route.

Every route writes at least once a second, so any step between consecutive
rows longer than MAX_STEP_S is a hole: rows that never reached QuestDB.
Run it after stopping and restarting QuestDB:

    docker compose stop questdb; sleep 30; docker compose start questdb
    python3 check_gaps.py
"""

import json
import urllib.parse
import urllib.request

QUESTDB = "http://localhost:9000"
MAX_STEP_S = 3

# label, table, timestamp column, filter. FUXA writes one row per tag, so
# follow one tag it writes at least once a second.
ROUTES = [
    ("fuxa", "scada_history", "timestamp", "WHERE tag_name = 'level'"),
    ("adapter", "t101_adapter", "ts", ""),
    ("node-red", "t101_nodered", "ts", ""),
]


def query(sql):
    url = f"{QUESTDB}/exec?" + urllib.parse.urlencode({"query": sql})
    with urllib.request.urlopen(url) as r:
        body = json.load(r)
    if "error" in body:
        raise RuntimeError(f"{body['error']}\n{sql}")
    return body["dataset"]


def main():
    for label, table, ts, where in ROUTES:
        count, first, last = query(f"SELECT count(), min({ts}), max({ts}) FROM {table} {where}")[0]
        holes = query(f"""
            SELECT prev_ts, {ts}, step_s FROM (
                SELECT {ts}, lag({ts}) OVER (ORDER BY {ts}) prev_ts,
                       datediff('s', lag({ts}) OVER (ORDER BY {ts}), {ts}) step_s
                FROM {table} {where}
            ) WHERE step_s > {MAX_STEP_S}
        """)
        print(f"{label} ({table}): {count} rows, {first} .. {last}")
        if not holes:
            print("  no holes")
        for prev_ts, ts_val, step in holes:
            print(f"  hole of {step} s: {prev_ts} -> {ts_val}")


if __name__ == "__main__":
    main()
