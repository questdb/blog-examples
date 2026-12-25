"""Generate the Grafana dashboard for T-101 (grafana/dashboards/t101.json).

    python3 grafana/build_dashboard.py
"""

import json
from pathlib import Path

DS = {"uid": "questdb", "type": "questdb-questdb-datasource"}


def target(sql, ref="A"):
    return {"refId": ref, "datasource": DS, "format": 1, "rawSql": " ".join(sql.split())}


def panel(pid, ptype, title, grid, sql, **extra):
    p = {"id": pid, "type": ptype, "title": title, "datasource": DS,
         "gridPos": dict(zip("xywh", grid)), "targets": [target(sql)]}
    p.update(extra)
    return p


PROCESS = """
SELECT timestamp AS time, level, inflow, outflow FROM (
  SELECT * FROM (
    SELECT timestamp, tag_name, avg(number_value) AS v FROM scada_history
    WHERE $__timeFilter(timestamp) AND tag_name IN ('level', 'inflow', 'outflow')
    SAMPLE BY $__interval
  ) PIVOT (avg(v) FOR tag_name IN ('level', 'inflow', 'outflow') GROUP BY timestamp)
) ORDER BY time
"""

CURRENT = """
SELECT timestamp AS time, avg(number_value) AS running_amps FROM scada_history
WHERE $__timeFilter(timestamp) AND tag_name = 'motor_current'
  AND number_value >= 5 AND number_value <= 35
SAMPLE BY $__interval
"""

STARTS = """
WITH runs AS (
  SELECT timestamp, number_value AS running,
         lag(number_value) OVER (ORDER BY timestamp) AS was_running,
         lead(timestamp) OVER (ORDER BY timestamp) AS next_ts
  FROM scada_history
  WHERE $__timeFilter(timestamp) AND tag_name = 'pump_running'
), hourly AS (
  SELECT timestamp,
         sum(CASE WHEN running = 1 AND was_running = 0 THEN 1 ELSE 0 END) AS starts,
         sum(CASE WHEN running = 1 THEN (next_ts::long - timestamp::long) / 60000000.0
                  ELSE 0 END) AS run_minutes
  FROM runs SAMPLE BY 1h
)
SELECT timestamp AS time, starts, run_minutes FROM hourly
"""

TRIPS = """
WITH alarms AS (
  SELECT timestamp, number_value::int AS word,
         lag(number_value::int) OVER (ORDER BY timestamp) AS prev_word
  FROM scada_history
  WHERE $__timeFilter(timestamp) AND tag_name = 'alarm_word'
)
SELECT timestamp AS time,
       CASE WHEN (word & 1) = 1 AND (prev_word & 1) = 0 THEN 'P-101 overload trip'
            WHEN (word & 8) = 8 AND (prev_word & 8) = 0 THEN 'P-101 failed to start'
            WHEN (word & 2) = 2 AND (prev_word & 2) = 0 THEN 'T-101 level high-high'
       END AS event
FROM alarms
WHERE ((word & 1) = 1 AND (prev_word & 1) = 0)
   OR ((word & 8) = 8 AND (prev_word & 8) = 0)
   OR ((word & 2) = 2 AND (prev_word & 2) = 0)
ORDER BY time DESC
"""

LATEST = """
SELECT tag_name, number_value FROM scada_history
WHERE timestamp IN '$now-5m..$now'
  AND tag_name IN ('level', 'motor_current', 'pump_starts')
LATEST ON timestamp PARTITION BY tag_name
"""


def stat_field(name, label, unit, decimals):
    return {"matcher": {"id": "byName", "options": name},
            "properties": [{"id": "displayName", "value": label},
                           {"id": "unit", "value": unit}, {"id": "decimals", "value": decimals}]}


def label(name, text):
    return {"matcher": {"id": "byName", "options": name},
            "properties": [{"id": "displayName", "value": text}]}


dashboard = {
    "uid": "t101",
    "title": "T-101 historian",
    "timezone": "browser",
    "refresh": "10s",
    "schemaVersion": 39,
    "time": {"from": "now-1h", "to": "now"},
    "panels": [
        panel(1, "timeseries", "Level and flows", (0, 0, 16, 9), PROCESS,
              interval="10s",
              fieldConfig={"defaults": {"custom": {"lineWidth": 2}}, "overrides": [
                  label("inflow", "Inflow"), label("outflow", "Outflow"),
                  {"matcher": {"id": "byName", "options": "level"},
                   "properties": [{"id": "displayName", "value": "Level"},
                                  {"id": "unit", "value": "percent"},
                                  {"id": "custom.axisPlacement", "value": "left"},
                                  {"id": "min", "value": 0}, {"id": "max", "value": 100}]},
                  {"matcher": {"id": "byRegexp", "options": "Inflow|Outflow"},
                   "properties": [{"id": "unit", "value": "m³/h"},
                                  {"id": "custom.axisPlacement", "value": "right"}]}]}),
        panel(2, "stat", "Now", (16, 0, 8, 9), LATEST,
              options={"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": True},
                       "textMode": "value_and_name", "colorMode": "none", "graphMode": "none"},
              transformations=[{"id": "rowsToFields", "options": {}}],
              fieldConfig={"defaults": {}, "overrides": [
                  stat_field("level", "Level", "percent", 1),
                  stat_field("motor_current", "P-101 current", "amp", 1),
                  stat_field("pump_starts", "P-101 starts", "none", 0)]}),
        panel(3, "timeseries", "P-101 running current", (0, 9, 16, 9), CURRENT,
              interval="1m",
              options={"legend": {"showLegend": False}},
              fieldConfig={"defaults": {
                  "unit": "amp", "decimals": 1,
                  "custom": {"lineWidth": 2, "thresholdsStyle": {"mode": "line+area"}},
                  "thresholds": {"mode": "absolute", "steps": [
                      {"color": "transparent", "value": None},
                      {"color": "red", "value": 21}]}}, "overrides": []}),
        panel(4, "table", "Trips and alarms", (16, 9, 8, 9), TRIPS),
        panel(5, "barchart", "P-101 starts and run minutes per hour", (0, 18, 24, 8), STARTS,
              timeFrom="24h",
              options={"xField": "time", "showValue": "auto", "groupWidth": 0.7},
              fieldConfig={"defaults": {}, "overrides": [
                  label("starts", "Starts"), label("run_minutes", "Run minutes")]}),
    ],
}

out = Path(__file__).with_name("dashboards") / "t101.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out}")
