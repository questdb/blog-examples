-- Example queries for the robot cell. Run them in the Web Console at
-- http://localhost:9000 once the cell has been running for a few minutes.

-- MQTT: the palletizing arm ------------------------------------------------

-- Boxes stacked and seconds lost to guard stops, per minute. The arm
-- reports ten times a second, so each guard_stop row is a tenth of a second.
-- Someone walks into the palletizing area every four minutes.
SELECT ts,
       max(cycle_count) - min(cycle_count) AS boxes,
       round(sum(CASE WHEN controller_state = 'guard_stop' THEN 0.1 ELSE 0 END), 1)
         AS guard_stop_s,
       last(layer) AS layer
FROM palletizer
WHERE robot_id = 'abb-pal-01' AND ts IN '$now-30m..$now'
SAMPLE BY 1m;

-- Each guard stop, from its first message to its last.
WITH flagged AS (
  SELECT ts, controller_state,
         CASE WHEN controller_state = 'guard_stop'
                AND lag(controller_state) OVER (ORDER BY ts) != 'guard_stop'
              THEN 1 ELSE 0 END AS starts
  FROM palletizer
  WHERE robot_id = 'abb-pal-01' AND ts IN '$now-1h..$now'
), numbered AS (
  SELECT ts, controller_state, sum(starts) OVER (ORDER BY ts CUMULATIVE) AS stop_no
  FROM flagged
)
SELECT stop_no, min(ts) AS started, max(ts) AS ended,
       round((max(ts) - min(ts)) / 1e9, 1) AS seconds
FROM numbered
WHERE controller_state = 'guard_stop'
GROUP BY stop_no
ORDER BY stop_no;

-- Motor temperatures per axis, from the array column. Arrays are
-- 1-indexed.
SELECT ts,
       round(avg(motor_temp[1]), 1) AS axis1_c,
       round(avg(motor_temp[2]), 1) AS axis2_c,
       round(avg(motor_temp[3]), 1) AS axis3_c,
       round(avg(motor_temp[4]), 1) AS axis4_c
FROM palletizer
WHERE ts IN '$now-30m..$now'
SAMPLE BY 1m;

-- Gaps: any message more than 300 ms after the previous one. The arm
-- reports ten times a second, so this should return nothing, even after a
-- QuestDB, Iggy or ingester restart.
SELECT ts, gap_ms FROM (
  SELECT ts, (ts - lag(ts) OVER (ORDER BY ts)) / 1000000 AS gap_ms
  FROM palletizer
  WHERE robot_id = 'abb-pal-01' AND ts IN '$now-1h..$now'
) WHERE gap_ms > 300;

-- Duplicates: rows against distinct timestamps. DEDUP keeps them equal,
-- whatever the broker or Iggy delivered twice.
SELECT robot_id, count() AS rows, count_distinct(ts) AS distinct_ts
FROM palletizer
WHERE ts IN '$now-1h..$now';

-- OPC UA: the machine-tending arm ------------------------------------------

-- The latest value of every variable the arm exposes.
SELECT ts, component, variable, value, text
FROM robot_nodes
WHERE robot_id = 'abb-tend-01' AND ts IN '$now-1h..$now'
LATEST ON ts PARTITION BY component, variable
ORDER BY component, variable;

-- Motor temperatures, one column per motor, with PIVOT.
SELECT * FROM (
  SELECT timestamp_floor('1m', ts) AS minute, component, value
  FROM robot_nodes
  WHERE robot_id = 'abb-tend-01' AND variable = 'MotorTemperature'
    AND ts IN '$now-30m..$now'
)
PIVOT (
  round(avg(value), 1)
  FOR component IN ('Motor1', 'Motor2', 'Motor3', 'Motor4', 'Motor5', 'Motor6')
  GROUP BY minute
)
ORDER BY minute;

-- How fast each motor is warming: the slope of its temperature, in degrees
-- per hour, over the last 30 minutes. A healthy motor at a steady load
-- levels off; a wearing one keeps climbing.
SELECT component,
       round(regr_slope(value, ts::long / 3.6e12), 1) AS degrees_per_hour,
       round(last(value), 1) AS now_c
FROM robot_nodes
WHERE robot_id = 'abb-tend-01' AND variable = 'MotorTemperature'
  AND ts IN '$now-30m..$now'
GROUP BY component
ORDER BY degrees_per_hour DESC;

-- Protective stops: each change of ProtectiveStop, and how long it lasted.
SELECT ts, value = 1 AS stopped,
       round((lead(ts) OVER (ORDER BY ts) - ts) / 1e9, 1) AS lasted_s
FROM robot_nodes
WHERE robot_id = 'abb-tend-01' AND component = 'SafetyState'
  AND variable = 'ProtectiveStop' AND ts IN '$now-1h..$now';

-- RTDE: the Universal Robots arm -------------------------------------------

-- Shoulder and elbow current peaks every 10 seconds. joint_current[2] is
-- the shoulder. Every fifth part is heavier, and shows as a higher peak.
SELECT ts,
       round(max(abs(joint_current[2])), 2) AS shoulder_peak_a,
       round(max(abs(joint_current[3])), 2) AS elbow_peak_a
FROM arm_state
WHERE ts IN '$now-5m..$now'
SAMPLE BY 10s;

-- The arm's mode minute by minute: powered off, idle, running, and any
-- protective stop in safety_mode.
SELECT ts, first(robot_mode) AS mode_at_start, last(robot_mode) AS mode_at_end,
       last(safety_mode) AS safety_mode, last(program_running) AS program_running
FROM arm_state
WHERE ts IN '$now-1h..$now'
SAMPLE BY 1m;

-- How late samples arrive: from the controller's timestamp to the adapter.
SELECT ts, round(avg(received_at - ts) / 1000000, 2) AS avg_ms,
       round(max(received_at - ts) / 1000000, 2) AS max_ms
FROM arm_state
WHERE ts IN '$now-10m..$now'
SAMPLE BY 1m;

-- The whole cell --------------------------------------------------------------

-- All three arms, minute by minute: boxes stacked and guard-stop seconds on
-- the palletizer, the tending arm's axis 3 motor temperature, and the
-- seconds the UR arm's shoulder ran above 6 A, which only happens while it
-- carries a heavy part. Every minute contains a heavy part, so a per-minute
-- peak would always read the same.
WITH pal AS (
  SELECT ts, max(cycle_count) - min(cycle_count) AS boxes,
         round(sum(CASE WHEN controller_state = 'guard_stop' THEN 0.1 ELSE 0 END), 1)
           AS guard_stop_s
  FROM palletizer
  WHERE ts IN '$now-30m..$now'
  SAMPLE BY 1m
), tend AS (
  SELECT ts, round(avg(value), 1) AS motor3_c
  FROM robot_nodes
  WHERE component = 'Motor3' AND variable = 'MotorTemperature'
    AND ts IN '$now-30m..$now'
  SAMPLE BY 1m
), ur AS (
  SELECT ts, round(60.0 * sum(CASE WHEN abs(joint_current[2]) >= 6
                                   THEN 1 ELSE 0 END) / count(), 1)
             AS ur_heavy_load_s
  FROM arm_state
  WHERE ts IN '$now-30m..$now'
  SAMPLE BY 1m
)
SELECT pal.ts, boxes, guard_stop_s, motor3_c, ur_heavy_load_s
FROM pal
LEFT JOIN tend ON (pal.ts = tend.ts)
LEFT JOIN ur ON (pal.ts = ur.ts)
ORDER BY pal.ts;
