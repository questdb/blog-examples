-- Queries over the robot telemetry tables. Run them in the Web Console at
-- http://localhost:9000 while the fleet is publishing.

-- Fleet status: the latest battery reading for every robot
SELECT ts, robot_id, status,
       round(percentage * 100, 1) AS battery_pct,
       round(voltage, 2) AS voltage,
       round(current, 2) AS current,
       round(temperature, 1) AS temperature
FROM robot_battery
WHERE ts IN '$now-1m..$now'
LATEST ON ts PARTITION BY robot_id
ORDER BY robot_id;

-- Where each robot is right now
SELECT ts, robot_id, round(x, 2) AS x, round(y, 2) AS y,
       round(degrees(yaw), 0) AS heading_deg, linear_vel
FROM robot_odom
WHERE ts IN '$now-10s..$now'
LATEST ON ts PARTITION BY robot_id
ORDER BY robot_id;

-- Trajectories downsampled from 20 Hz to one point per second
SELECT ts, robot_id, last(x) AS x, last(y) AS y,
       avg(linear_vel) AS speed
FROM robot_odom
WHERE ts IN '$now-5m..$now'
SAMPLE BY 1s;

-- Vibration: spread of vertical acceleration per robot, per minute.
-- robot_03's wheel bearing shows up as a steadily growing value.
SELECT ts, robot_id,
       round(stddev_samp(accel_z), 3) AS vibration,
       round(max(abs(accel_z - 9.81)), 3) AS peak
FROM robot_imu
WHERE ts IN '$now-15m..$now'
SAMPLE BY 1m;

-- Stalls: motors drawing high current while the robot is not moving.
-- Battery readings (1 Hz) are matched to the odometry reading just before
-- them (20 Hz) with an ASOF JOIN.
SELECT b.ts, b.robot_id, round(b.current, 1) AS current,
       o.linear_vel, round(o.x, 2) AS x, round(o.y, 2) AS y
FROM robot_battery b
ASOF JOIN robot_odom o ON (robot_id) TOLERANCE 1s
WHERE b.ts IN '$now-15m..$now'
  AND b.status = 'discharging'
  AND b.current > 8
  AND abs(o.linear_vel) < 0.01;

-- Distance travelled per robot over the last 15 minutes
WITH steps AS (
  SELECT ts, robot_id,
         x - lag(x) OVER (PARTITION BY robot_id ORDER BY ts) AS dx,
         y - lag(y) OVER (PARTITION BY robot_id ORDER BY ts) AS dy
  FROM robot_odom
  WHERE ts IN '$now-15m..$now'
)
SELECT robot_id, round(sum(sqrt(dx * dx + dy * dy)), 1) AS distance_m
FROM steps
ORDER BY robot_id;

-- Time spent charging per robot, per 5 minutes (battery reports at 1 Hz)
SELECT ts, robot_id,
       sum(CASE WHEN status = 'charging' THEN 1 ELSE 0 END) AS charging_s,
       round(min(percentage) * 100, 1) AS min_battery_pct
FROM robot_battery
WHERE ts IN '$now-30m..$now'
SAMPLE BY 5m;

-- Delivery latency: from the ROS header stamp to the ingester callback
SELECT robot_id, count() AS readings,
       round(avg(datediff('u', ts, received_at)) / 1000, 2) AS avg_ms,
       round(max(datediff('u', ts, received_at)) / 1000, 2) AS max_ms
FROM robot_imu
WHERE ts IN '$now-1m..$now'
ORDER BY robot_id;

-- A 1-second IMU rollup that QuestDB keeps up to date as rows arrive
CREATE MATERIALIZED VIEW IF NOT EXISTS robot_imu_1s AS (
  SELECT ts, robot_id,
         avg(accel_x) AS accel_x,
         avg(accel_y) AS accel_y,
         stddev_samp(accel_z) AS vibration,
         max(abs(gyro_z)) AS max_turn_rate
  FROM robot_imu
  SAMPLE BY 1s
) PARTITION BY DAY TTL 30 DAYS;

-- The latest battery reading per robot, kept as a one-row-per-robot view
CREATE MATERIALIZED VIEW IF NOT EXISTS robot_battery_latest AS (
  SELECT ts, robot_id, status, percentage, voltage, current, temperature
  FROM robot_battery
) EXPIRE ROWS KEEP LATEST ON ts PARTITION BY robot_id;
