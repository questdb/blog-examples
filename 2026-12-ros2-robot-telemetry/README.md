# Robot telemetry from ROS 2 into QuestDB

Code for the QuestDB blog post
[Robot telemetry from ROS 2 into QuestDB, from one robot to a fleet](https://questdb.com/blog/ros2-robot-telemetry-questdb/).

Five simulated warehouse robots publish standard ROS 2 messages, and their
telemetry goes into QuestDB in one of two ways:

![Native path: every robot runs a native_ingest node that writes to QuestDB over QWP. rosbridge path: every robot runs rosbridge, and one central rosbridge_ingest script reads every robot over WebSocket and writes to QuestDB over QWP](ingest-paths.svg)

- **Native**: a ROS 2 node on each robot writes the robot's topics to QuestDB
  over QWP, QuestDB's binary protocol.
- **rosbridge**: each robot runs
  [rosbridge](https://github.com/RobotWebTools/rosbridge_suite), and one
  central Python script, with no ROS installed, reads every robot over
  WebSocket and writes the whole fleet.

You need Docker with Compose. Everything else runs in containers.

## Run it

```bash
git clone https://github.com/questdb/blog-examples.git
cd blog-examples/2026-12-ros2-robot-telemetry
docker compose up -d
```

This builds the images, starts QuestDB, creates the tables and starts five
robots, each with its native ingester. The first build takes a few minutes.

Open the Web Console at http://localhost:9000 and run the queries in
`queries.sql`. `robot_03`'s vibration grows after the first minute, and
`robot_05` stalls for 20 seconds every three minutes, so give the fleet a few
minutes before running the stall query.

To open the dashboard, choose **Import tabs** from the menu on the right of
the Web Console tab bar and pick `dashboard.json`.

### The rosbridge path

```bash
docker compose down
NATIVE_INGEST=false RECORD_BAG=true docker compose --profile bridge up -d
```

The robots now run without their native ingester, each recording its topics
to a rosbag, and one central ingester reads all five. Each robot's recordings
go to `bags/robot-0N` in this folder, which stands in for the robot's own
disk.

### Stop it

```bash
docker compose --profile bridge down
```

Add `-v` to also delete the `ros2-questdb-data` volume with the data. Delete
the `bags/` folder when you no longer need the recordings.

## What it simulates

Each robot is its own container with its own ROS graph, as on real robots.
`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` keeps each graph inside its
container even though all of them share one Docker network. Each robot
patrols its own aisle of a 40 by 20 metre warehouse and publishes:

| Topic | Type | Rate |
| --- | --- | --- |
| `/odom` | `nav_msgs/msg/Odometry` | 20 Hz |
| `/imu` | `sensor_msgs/msg/Imu` | 100 Hz |
| `/battery` | `sensor_msgs/msg/BatteryState` | 1 Hz |

That's 121 messages per second per robot. Robots go to charge when their
battery drops below 20%, which happens every few minutes because the
batteries drain far faster than real ones. Two robots misbehave:

- `robot_03` develops a wheel bearing vibration: its IMU noise grows steadily
  after the first minute.
- `robot_05` gets stuck for 20 seconds every three minutes, drawing stall
  current while it doesn't move.

Topic names carry no robot name, as on most real robots, so the ingesters
take the robot's name from their configuration.

### Tables

`tables.py` creates three tables before the robots start, one per message
type:

| Table | Columns |
| --- | --- |
| `robot_odom` | `x`, `y`, `yaw`, `linear_vel`, `angular_vel` |
| `robot_imu` | `accel_x/y/z`, `gyro_x/y/z` |
| `robot_battery` | `status`, `voltage`, `current`, `percentage`, `temperature` |

Every table also has `ts`, the message's ROS header stamp, as the designated
timestamp in nanoseconds; `robot_id` as a `SYMBOL`; and `received_at`, when
the ingester received the message, to measure delivery latency. Tables are
partitioned by day, keep 7 days (`TTL 7 DAYS`) and deduplicate on
`(ts, robot_id)`, so resending or replaying a reading rewrites the same row
instead of adding a duplicate.

The header stamp comes from each robot's own clock, so keep the robots'
clocks synchronised with NTP or chrony.

### Queries and dashboard

`queries.sql` has the latest battery reading and position per robot
(`LATEST ON`), trajectories downsampled to 1 Hz (`SAMPLE BY`), vibration per
minute, stalls (`ASOF JOIN` of 1 Hz battery readings to 20 Hz odometry),
distance travelled (`lag()`), time spent charging, delivery latency, and two
materialized views: a 1-second IMU rollup and a one-row-per-robot latest
battery view.

`dashboard.json` is a Web Console notebook with a fleet map, battery levels,
vibration, motor current, stalls and delivery latency, refreshing every few
seconds.

## Configuration

### Compose variables

| Variable | Default | Effect |
| --- | --- | --- |
| `NATIVE_INGEST` | `true` | Run the native ingester on each robot |
| `RECORD_BAG` | `false` | Record `/odom`, `/imu` and `/battery` to a rosbag on each robot |
| `FLUSH_INTERVAL` | `1` | Seconds between the native ingesters' flushes |
| `MERGE_APPEND` | `true` | QuestDB [merge-append partitions](https://questdb.com/docs/concepts/merge-append-partitions/), see [Commit size](#commit-size-and-merge-append) |

The QuestDB service also lowers the worker idle thresholds, see
[Idle workers and CPU](#idle-workers-and-cpu).

### Ingester options

`native_ingest.py`, `rosbridge_ingest.py` and `rosbag_backfill.py` take:

| Option | Effect |
| --- | --- |
| `--conf` | QuestDB connect string. Default: `$QDB_CLIENT_CONF`, or `ws::addr=localhost:9000;` |
| `--table-prefix` | Prefix for table names. Default: `robot_` |
| `--flush-interval` | Seconds between flushes, so between commits. Default: 1. Not on the backfill |

`native_ingest.py` also takes `--robot-id`. `rosbridge_ingest.py` takes
`--robot robot_id=host:port` once per robot, or a comma-separated list in
`$ROBOTS`. On each robot, `robot.launch.py` takes `robot_id`,
`native_ingest`, `record_bag` and `flush_interval`, which Compose sets from
the variables above.

Both ingesters connect with `auto_flush="off"`, so they flush only on their
timer. Otherwise the QuestDB Python client also flushes whenever 600 rows are
waiting, which a central ingester reaches several times a second.

The robots connect with
`ws::addr=questdb:9000;lazy_connect=on;sf_dir=/var/lib/telemetry;`.
`lazy_connect=on` lets a robot start collecting while QuestDB is unreachable,
and `sf_dir` keeps rows QuestDB hasn't acknowledged on the robot's disk, so
they survive a restart of the ingester. See
[store-and-forward](https://questdb.com/docs/high-availability/store-and-forward/when-to-use/).

For QuestDB Enterprise, add credentials to the connect string, for example
`wss::addr=questdb.example.com:9000;token=<token>;`. The robots only write
rows, so their token needs no permission to create tables.

### Running the central ingester outside Docker

Each robot's rosbridge is published on ports 9091 to 9095:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python rosbridge_ingest.py \
  --robot robot_01=localhost:9091 --robot robot_02=localhost:9092 \
  --robot robot_03=localhost:9093 --robot robot_04=localhost:9094 \
  --robot robot_05=localhost:9095
```

Run one path at a time against the same tables. To compare them side by
side, create a second set with
`docker compose run --rm tables python tables.py --conf "ws::addr=questdb:9000;" --table-prefix bridge_`
and give the central ingester `--table-prefix bridge_`.

## After a network drop

Neither path loses data when a robot drops off the network, but they recover
differently.

The **native** ingester keeps collecting while it's offline and sends the
backlog when the connection comes back, with nothing else involved.

**rosbridge** doesn't keep messages for a client it can't reach, and the
central ingester keeps reporting the robot as connected. With
`RECORD_BAG=true`, each robot also runs

```bash
ros2 bag record --max-bag-duration 30 --topics /odom /imu /battery
```

in `/var/lib/rosbags`, starting a new folder at every launch and a new file
every 30 seconds. Once the robot is back on the network, `rosbag_backfill.py`
fills its gaps from the finished files:

```bash
docker compose run --rm backfill --robot-id robot_02 --bag-dir /bags/robot-02
```

or, outside Docker:

```bash
.venv/bin/python rosbag_backfill.py --robot-id robot_02 --bag-dir bags/robot-02
```

The script skips any file the recorder is still writing, asks QuestDB where
the robot's IMU rows have gaps longer than `--min-gap-ms` (default 1000),
and writes the `/odom`, `/imu` and `/battery` messages that fall in a gap,
one file at a time in recording order:

```sql
SELECT prev_ts AS gap_from, ts AS gap_to,
       datediff('T', prev_ts, ts) / 1000.0 AS seconds
FROM (
    SELECT ts, lag(ts) OVER (ORDER BY ts) AS prev_ts
    FROM robot_imu
    WHERE robot_id = 'robot_02' AND ts IN '$today'
)
WHERE datediff('T', prev_ts, ts) > 1000;
```

Running it again is harmless: it finds no gaps and writes nothing. On a real
fleet, copy each robot's finished files off the robot first, and delete them
once they're backfilled: recordings use about 3 MB a minute per robot, and
`ros2 bag record` never deletes old files.

| | Native | rosbridge |
| --- | --- | --- |
| On the robot | QuestDB client, token | rosbridge, rosbag recorder |
| After a network drop | Resends the backlog by itself | Backfill from the robot's rosbag files |
| Cost on QuestDB | Higher, every robot is a concurrent writer | Lowest, one writer for the fleet |

## Fleets of hundreds of robots or more

With one native ingester per robot, every robot holds a connection to QuestDB
and needs a WAL writer for each table. Two QuestDB defaults stop the fleet at
a few hundred robots:

| Setting | Default | What it limits |
| --- | --- | --- |
| `http.net.connection.limit`, `http.net.active.connection.limit` | 256 | Open connections |
| `cairo.wal.writer.pool.max.segments` | 10 | WAL writers per table; ran out between 250 and 500 robots |

Raise them on the `questdb` service in `docker-compose.yml`, or in
`server.conf`, and restart QuestDB:

```yaml
      QDB_HTTP_NET_CONNECTION_LIMIT: "10000"
      QDB_HTTP_NET_ACTIVE_CONNECTION_LIMIT: "10000"
      QDB_CAIRO_WAL_WRITER_POOL_MAX_SEGMENTS: "200"
```

QuestDB logs every commit at the default INFO level. With thousands of
commits a second, raising the console log level saved about a core at 1,000
robots, and kept the queue of pending commits at 1,500 robots in the tens
instead of the hundreds:

```yaml
      QDB_LOG_W_STDOUT_LEVEL: "ERROR"
```

A central writer goes much further, because it turns many robots' data into
one commit. A single `rosbridge_ingest.py` won't read tens of thousands of
robots, so at that scale run several, each with its own `--robot` list. Past
50,000 robots the IMU table, which carries 83% of the rows, becomes the
limit, because QuestDB applies each table's commits on one thread. Splitting
the fleet across more than one set of tables, for example one set per site,
lets several threads share that work. Fleet-wide queries then read every
set, with `UNION ALL` or a view.

### Idle workers and CPU

QuestDB's worker threads spin for a while before sleeping when they run out
of work. With commits arriving all the time they rarely sleep, so with the
default settings QuestDB's CPU reads several times higher than the work
needs. `docker-compose.yml` lowers the thresholds so idle workers sleep
sooner, and every CPU figure below was measured with them:

```yaml
      QDB_SHARED_WORKER_NAP_THRESHOLD: "100"        # default 7000
      QDB_SHARED_WORKER_SLEEP_THRESHOLD: "1000"     # default 10000
      QDB_WAL_APPLY_WORKER_NAP_THRESHOLD: "100"     # default 7000
      QDB_WAL_APPLY_WORKER_SLEEP_THRESHOLD: "1000"  # default 10000
```

With the defaults, the five-robot runs read about 375% instead of 47%
flushing every 100 ms, and about 51% instead of 12% flushing every second.

## Load test

`load_test.py` replaces the robots with a synthetic fleet of up to tens of
thousands of robots, to find where QuestDB stops keeping up. It runs no ROS:
it writes rows straight to QuestDB at the simulator's rates, 121 rows per
second per robot, with each robot's clock a few milliseconds off so rows from
different robots interleave as in a real fleet. It writes `load_odom`,
`load_imu` and `load_battery`, creating them if needed, and never touches the
`robot_` tables.

| `--mode` | Writers | Like |
| --- | --- | --- |
| `robots` | One connection per robot, each flushing its own data every `--flush-interval` seconds, at its own random moment | The native ingester on every robot |
| `central` | `--workers` connections, each flushing one second of data for its share of the fleet every second | A central ingester |

With QuestDB from this compose file, and the robots stopped:

```bash
docker compose stop robot-01 robot-02 robot-03 robot-04 robot-05
docker compose --profile loadtest run --rm load-test \
  python load_test.py --mode central --robots 20000 --workers 4
```

Or against any QuestDB, without Docker:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-loadtest.txt
.venv/bin/python load_test.py --mode central --robots 20000 \
  --conf "ws::addr=questdb.example.com:9000;"
```

| Option | Effect |
| --- | --- |
| `--mode` | `robots` or `central` |
| `--robots` | Size of the fleet |
| `--workers` | Writer processes; the fleet is split evenly between them. Default: 4 |
| `--duration` | Seconds to run. Default: 120 |
| `--conf` | QuestDB connect string. Default: `$QDB_CLIENT_CONF`, or `ws::addr=localhost:9000;` |
| `--table-prefix` | Prefix for table names. Default: `load_` |
| `--flush-interval` | `--mode robots` only: seconds between each robot's flushes. Default: 1 |
| `--first-robot` | Number of the first robot, to split one fleet across several load generators. Default: 0 |

`--mode robots` past about 250 robots needs the server settings in
[Fleets of hundreds of robots or more](#fleets-of-hundreds-of-robots-or-more)
raised first.

Generating the data takes CPU too, so for a real measurement run the load
test on a different machine from QuestDB. `--mode robots` used about 80% of
a 64-vCPU machine at 1,000 robots. Split bigger fleets across machines, for
example `--robots 1000 --first-robot 0` on one and
`--robots 1000 --first-robot 1000` on the other.

### Reading the results

Give each step 30 seconds to settle, then watch three things.

How far behind each writer is, which `load_test.py` prints every second, for
example `writer 0: 188 ms behind`. A steady number below a second is fine; a
growing one means the writer can't keep up.

Whether QuestDB applies commits as fast as they arrive. A number that keeps
growing means it's falling behind:

```sql
SELECT name, sequencerTxn - writerTxn AS pending_commits
FROM wal_tables()
WHERE name LIKE 'load_%';
```

How many rows arrive, over the last minute, leaving out the newest ten
seconds. Expect 100 IMU rows per second per robot:

```sql
SELECT count() / 60 AS imu_rows_per_s, count_distinct(robot_id) AS robots
FROM load_imu
WHERE ts IN '$now-70s..$now-10s';
```

Increase `--robots` step by step until one of them stops holding. To start
each step from empty tables, drop them first:

```sql
DROP TABLE load_imu;
DROP TABLE load_odom;
DROP TABLE load_battery;
```

## Measured results

Unless noted, QuestDB 10.2.0 ran on an AWS m8ib.2xlarge (8 vCPUs, 32 GB) in
Docker, with the same settings as the `questdb` service in
`docker-compose.yml`, and its data on a gp3 volume at the gp3 maximum of 80,000 IOPS and 2,000 MiB/s. Robots and load
generators ran on c7i.16xlarge machines in the same availability zone. CPU
figures are `docker stats ros2-questdb-db` samples, where 100% is one core.
Disk writes are `iostat` samples on the QuestDB host. None of the runs had
the materialized views from `queries.sql`, which add work on every commit.
Your numbers will differ, so measure your own setup.

### Commit size and merge-append

Each flush is one commit per table, and QuestDB pays per commit, not per row.
When several robots write to one table, their commits interleave, so many of
them reach behind rows another robot already wrote. Merge-append writes those
out-of-order rows without rewriting the rest of the partition.

Write amplification is the number of rows QuestDB writes to disk per row
committed, from `tables()`:

```sql
SELECT table_name, table_write_amp_p50, table_write_amp_p99
FROM tables()
WHERE table_name LIKE 'robot_%';
```

| Native path, 5 robots | Flush every 100 ms, merge-append on | Flush every 1 s, merge-append off | Flush every 1 s, merge-append on |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 5 | 5 |
| IMU write amplification, p50 / p99 | 760 / 1,632 | 612 / 1,208 | 68 / 163 |
| Odometry write amplification, p50 / p99 | 2,304 / 8,096 | 612 / 1,208 | 304 / 812 |
| QuestDB CPU | about 47% | about 20% | about 12% |

| Merge-append on | Native, 5 writers, flush every 1 s | rosbridge, 1 writer, flush every 1 s | rosbridge, 1 writer, flush every 100 ms |
| --- | --- | --- | --- |
| Commits per second, per table | 5 | 1 | 10 |
| IMU write amplification, p50 / p99 | 68 / 163 | 1.0 / 26 | 1.0 / 1.0 |
| Odometry write amplification, p50 / p99 | 304 / 812 | 1.0 / 1.0 | 1.0 / 1.0 |
| QuestDB CPU | about 12% | about 7% | about 10% |

| 50 robots, flush every 1 s | Native, 50 writers | Native, 50 writers, merge-append off | rosbridge, 1 writer |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 50 | 1 |
| IMU write amplification, p50 / p99 | 74 / 164 | 2,928 / 7,616 | 1.0 / 5.0 |
| Odometry write amplification, p50 / p99 | 392 / 816 | 5,856 / 12,160 | 1.0 / 14 |
| QuestDB CPU | about 56% | about 140% | about 8% |

A single writer's rows mostly arrive in order, so the central ingester can
commit ten times a second for less than five robots flushing once a second
cost QuestDB. Fifty robots flushing once a second cost about as much as five
flushing every 100 ms, because both make 50 commits per second per table.

To reproduce a column, start each run from empty tables and measure for three
minutes. On the QuestDB machine:

```bash
docker compose down -v
MERGE_APPEND=true docker compose up -d questdb tables
```

For five robots on the same machine, start them with the run's settings, for
example the 100 ms column:

```bash
FLUSH_INTERVAL=0.1 docker compose up -d
```

and the rosbridge columns, with the central ingester's flush set on its
command line:

```bash
NATIVE_INGEST=false docker compose up -d
docker compose --profile bridge run -d --name ros2-questdb-bridge-ingest-test \
  bridge-ingest python rosbridge_ingest.py --flush-interval 0.1
```

For fifty robots, or robots on another machine, `fleet.py` writes a Compose
file for any number of robots, using the images `docker compose build` made:

```bash
docker compose build
python3 fleet.py --robots 50 --path native --flush-interval 1 --questdb <questdb-host>
docker compose -f fleet.yml up -d
```

`--path bridge` starts the robots without their native ingester, plus one
central `rosbridge_ingest.py` for all of them. Leave out `--questdb` to write
to the QuestDB started by `docker-compose.yml` on the same machine. Stop the
fleet with `docker compose -f fleet.yml down`.

After three minutes, read write amplification with the query above and
QuestDB's CPU with `docker stats ros2-questdb-db`.

### Network drop

We disconnected `robot_02` for 76 seconds, with both paths running, each
writing its own set of tables:

```bash
docker network disconnect ros2-questdb_default ros2-questdb-robot-02
# 76 seconds later
docker network connect ros2-questdb_default ros2-questdb-robot-02
```

| Path | `robot_02` IMU rows over the 133 seconds around the drop | Other robots |
| --- | --- | --- |
| Native | 13,324 | 13,324 to 13,325 |

On the rosbridge path, rosbridge logged `Write queue full, dropping outgoing
message` 99 times, and resumed `robot_02` about 28 seconds after the network
came back, so QuestDB's gap was 95 seconds. With recording on, over a window
of 196 seconds around the drop:

| `robot_02` | IMU rows | `robot_01`, never dropped |
| --- | --- | --- |
| Before the backfill | 6,575 | 16,065 |
| After the backfill | 16,061 | 16,065 |

The backfill wrote 11,478 rows across the three tables in 1.6 seconds,
including the container start. This backfill run was local, on Docker
Desktop on Apple silicon, on the rosbridge path only.

### Load test, central writers

`--mode central --workers 4`, each step from empty tables, measured for 90
seconds after 40 seconds of warm-up:

| Robots | Rows per second | QuestDB CPU | Disk writes | Pending commits | Result |
| --- | --- | --- | --- | --- | --- |
| 40,000 | 4.83 million | about 1.7 cores | about 1,130 MB/s | 0 | Kept up |
| 50,000 | 6.06 million | about 2.3 cores | about 1,300 MB/s | 0 | Kept up |
| 60,000 | 7.16 of 7.26 million | about 2.6 cores | about 1,430 MB/s | IMU 4 to 15 | Falling behind slowly |
| 70,000 | 7.48 of 8.47 million | about 3.2 cores | about 1,250 MB/s | IMU 56 to 164 | Falling behind |

Past 50,000 robots the IMU table fell behind while the other two didn't,
with the disk and most of the CPU still free. We then split the fleet across
two sets of tables, running two load generators, two writers each:

```bash
# first generator
python load_test.py --mode central --robots 35000 --workers 2 --table-prefix load_a_
# second generator
python load_test.py --mode central --robots 35000 --workers 2 --first-robot 35000 --table-prefix load_b_
```

| Robots, two sets of tables | Rows per second | QuestDB CPU | Disk writes | Pending commits | Result |
| --- | --- | --- | --- | --- | --- |
| 70,000 | 8.45 million | about 2.7 cores | about 1,670 MB/s | About 10, steady | Kept up, disk 99% busy |
| 80,000 | 9.47 of 9.68 million | about 3.5 cores | about 1,640 MB/s | Under 15 | Writers falling behind, disk 99% busy |

### Load test, one writer per robot

`--mode robots --workers 32`, with the connection and WAL writer limits from
[Fleets of hundreds of robots or more](#fleets-of-hundreds-of-robots-or-more)
raised. Up to 1,000 robots from one load generator, and from two above that.
Commits per second are from `wal_tables()`:

| Robots | Flush every | Rows per second | Commits per second | QuestDB CPU | Pending commits | IMU write amp, p50 / p99 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 1 s | 12,100 | 300 | about 0.9 cores | 0 to 2 | 90 / 164 |
| 250 | 1 s | 30,250 | 750 | about 1.9 cores | 0 | 152 / 245 |
| 500 | 1 s | 60,500 | 1,500 | about 3.2 cores | 0 | 260 / 372 |
| 1,000 | 1 s | 121,000 | 3,000 | about 4.6 cores | Under 20 | 204 / 560 |
| 1,500 | 1 s | 181,500 | 4,500 | about 4.2 cores | Hundreds, steady | 107 / 408 |
| 2,000 | 1 s | 242,000 | 6,000 | about 2.5 cores | 9,000 to 15,000, steady | 1 / 6 |
| 1,000 | 10 s | 121,000 | 300 | about 3.1 cores | 0 to 4 | 504 / 1,304 |
| 2,000 | 10 s | 242,000 | 600 | about 5.4 cores | IMU 6 to 81 | 428 / 1,824 |

The 2,000-robot, 1 s step ran for three minutes to check that its queue
didn't grow: it held at about two seconds' worth of commits, and QuestDB
applied every row. Its low write amplification comes from that queue, since
QuestDB applies a backlog of commits together as one sorted block. The disk
wrote under 130 MB/s in every step, so the limit here is the work QuestDB
does per commit, not the hardware.

Flushing every 10 seconds sends the same rows in a tenth of the commits, but
each commit reaches 10 seconds back, behind rows other robots already wrote.
Write amplification rose, and at 2,000 robots it cost more CPU than flushing
every second.

## Files

| File | Purpose |
| --- | --- |
| `docker-compose.yml` | QuestDB, the table setup, five robots, the central ingester, the backfill and the load test |
| `robot.launch.py` | Everything on one robot: the simulator, rosbridge, the native ingester and the rosbag recorder |
| `robot_sim.py` | ROS 2 node standing in for a robot's drivers |
| `native_ingest.py` | ROS 2 node on the robot, writing its telemetry to QuestDB |
| `rosbridge_ingest.py` | Central client writing every robot's telemetry to QuestDB through rosbridge |
| `rosbag_backfill.py` | Fills a robot's gaps in QuestDB from its rosbag files |
| `tables.py` | Table definitions, and a script that creates them |
| `queries.sql` | Example queries and materialized views |
| `dashboard.json` | Web Console dashboard |
| `fleet.py` | Writes a Compose file for a fleet of any size |
| `load_test.py` | Synthetic fleet, with no ROS, to find how much QuestDB can ingest |
| `Dockerfile` | Robot image: ROS 2 Jazzy, rosbridge and the QuestDB Python client |
| `Dockerfile.bridge`, `requirements.txt` | Python image for the central ingester, the backfill and the table setup |
| `Dockerfile.loadtest`, `requirements-loadtest.txt` | Python image for the load test |
| `ingest-paths.svg` | The diagram above |

Tested with QuestDB 10.2.0, ROS 2 Jazzy, the `questdb` Python client 6.1.0,
`roslibpy` 2.1.0, `mcap` 1.6.0 and `mcap-ros2-support` 0.6.0. The images
build for amd64 and arm64.
