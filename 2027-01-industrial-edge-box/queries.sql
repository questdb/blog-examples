-- Historian queries for T-101. Run them in the QuestDB web console,
-- http://localhost:9000. FUXA stores one row per tag change in scada_history.

-- 1. The latest value of every tag
SELECT timestamp, tag_name, number_value
FROM scada_history
WHERE timestamp IN '$now-5m..$now'
LATEST ON timestamp PARTITION BY tag_name;

-- 2. One row per minute with the process values side by side
SELECT * FROM (
  SELECT timestamp, tag_name, avg(number_value) AS v
  FROM scada_history
  WHERE timestamp IN '$now-1h..$now'
    AND tag_name IN ('level', 'inflow', 'outflow', 'motor_current')
  SAMPLE BY 1m
)
PIVOT (avg(v) FOR tag_name IN ('level', 'inflow', 'outflow', 'motor_current') GROUP BY timestamp)
ORDER BY timestamp;

-- 3. P-101 starts and run time per hour
WITH runs AS (
  SELECT timestamp,
         number_value AS running,
         lag(number_value) OVER (ORDER BY timestamp) AS was_running,
         lead(timestamp) OVER (ORDER BY timestamp) AS next_ts
  FROM scada_history
  WHERE tag_name = 'pump_running' AND timestamp IN '$today'
)
SELECT timestamp,
       sum(CASE WHEN running = 1 AND was_running = 0 THEN 1 ELSE 0 END) AS starts,
       sum(CASE WHEN running = 1
                THEN (next_ts::long - timestamp::long) / 60000000.0
                ELSE 0 END) AS run_minutes
FROM runs
SAMPLE BY 1h;

-- 4. Motor current while running, every 10 minutes: a slow climb at the same
--    flow is the classic sign of a wearing bearing. Inrush at start is left out.
SELECT timestamp,
       avg(number_value) AS amps,
       min(number_value) AS min_amps,
       max(number_value) AS max_amps
FROM scada_history
WHERE tag_name = 'motor_current'
  AND number_value >= 5 AND number_value <= 35
  AND timestamp IN '$now-8h..$now'
SAMPLE BY 10m;

-- 4b. The same, as one number: how fast the running current is climbing
SELECT regr_slope(number_value, timestamp::long / 3600000000.0) AS amps_per_hour,
       count() AS samples
FROM scada_history
WHERE tag_name = 'motor_current'
  AND number_value >= 5 AND number_value <= 35
  AND timestamp IN '$now-8h..$now';

-- 5. Every P-101 overload trip, from bit 0 of the PLC's alarm word
WITH alarms AS (
  SELECT timestamp,
         number_value::int AS word,
         lag(number_value::int) OVER (ORDER BY timestamp) AS prev_word
  FROM scada_history
  WHERE tag_name = 'alarm_word' AND timestamp IN '$today'
)
SELECT timestamp AS tripped_at
FROM alarms
WHERE (word & 1) = 1 AND (prev_word & 1) = 0;
