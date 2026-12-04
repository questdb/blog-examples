# Robot telemetry from ROS 2 into QuestDB

Companion code for an upcoming QuestDB blog post on storing and querying ROS 2
robot telemetry.

A fleet of five simulated warehouse robots publishes standard ROS 2 messages.
Each robot is its own container, with its own ROS graph, as on real robots:
nothing on one robot can see another robot's topics. The telemetry reaches
QuestDB over the QuestDB Wire Protocol (QWP) in one of two ways:

![Native path: every robot runs a native_ingest node that writes to QuestDB over QWP. rosbridge path: every robot runs rosbridge, and one central rosbridge_ingest script reads every robot over WebSocket and writes to QuestDB over QWP](ingest-paths.svg)

- **Native**: a ROS 2 node on each robot subscribes to the robot's topics and
  writes them to QuestDB. Messages arrive as typed objects from DDS, with no
  JSON in between. When the robot loses its network, the node keeps
  collecting and sends the backlog when the connection comes back.
- **rosbridge**: every robot runs
  [rosbridge](https://github.com/RobotWebTools/rosbridge_suite), which serves
  its ROS graph as JSON over a WebSocket. One plain Python script, with no ROS
  install, connects to every robot and writes the whole fleet. The robots
  need no QuestDB client or credentials. rosbridge doesn't keep messages for
  a client it can't reach, so each robot also records its telemetry to a
  rosbag, and `rosbag_backfill.py` fills any gap from those files after a
  network drop.

Both write the same tables, timestamped with each message's ROS header stamp.

## What's inside

| File | Purpose |
| --- | --- |
| `docker-compose.yml` | QuestDB, the table setup, five robots, the central rosbridge ingester and the backfill |
| `robot.launch.py` | Everything that runs on one robot: the simulator, rosbridge, the native ingester and the rosbag recorder |
| `robot_sim.py` | ROS 2 node standing in for a robot's drivers |
| `native_ingest.py` | ROS 2 node on the robot, writing its telemetry to QuestDB |
| `rosbridge_ingest.py` | Central client writing every robot's telemetry to QuestDB through rosbridge |
| `rosbag_backfill.py` | Central script filling a robot's gaps in QuestDB from its rosbag files |
| `tables.py` | Table definitions, and a script that creates the tables |
| `queries.sql` | Example queries and materialized views |
| `dashboard.json` | A live fleet dashboard for the Web Console |
| `Dockerfile` | The robot image: ROS 2 Jazzy, rosbridge and the QuestDB Python client |
| `Dockerfile.bridge` | Python image for the central ingester, the backfill and the table setup, with no ROS |
| `load_test.py` | Synthetic fleet, with no ROS, to find how much QuestDB can ingest |
| `Dockerfile.loadtest`, `requirements-loadtest.txt` | Python image for the load test |
| `ingest-paths.svg` | The diagram of the two paths above |

Tested with QuestDB 10.2.0, ROS 2 Jazzy, the `questdb` Python client 6.1.0,
`roslibpy` 2.1.0, `mcap` 1.6.0 and `mcap-ros2-support` 0.6.0, on Docker
Desktop on Apple silicon. The ROS image is also
published for amd64.

## The simulated fleet

Each robot patrols its own aisle of a 40 by 20 metre warehouse and publishes:

| Topic | Type | Rate |
| --- | --- | --- |
| `/odom` | `nav_msgs/msg/Odometry` | 20 Hz |
| `/imu` | `sensor_msgs/msg/Imu` | 100 Hz |
| `/battery` | `sensor_msgs/msg/BatteryState` | 1 Hz |

That's about 121 messages per second per robot, 605 for the fleet. Topic names
carry no robot name, as on most real robots, so the ingesters take the robot's
name from their configuration.

Robots go to charge when their battery drops below 20%. Batteries drain far
faster than real ones, so this happens every few minutes. Two robots
misbehave, so the queries have something to find:

- `robot_03` develops a wheel bearing vibration: its IMU noise grows steadily
  after the first minute.
- `robot_05` gets stuck for 20 seconds every three minutes: it stops moving
  while its motors draw stall current.

The ROS containers set `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, which keeps
each robot's ROS graph inside its container even though all of them share one
Docker network.

## Run it

### Native path

```bash
docker compose up -d
```

This starts QuestDB, creates the tables, and starts five robots, each with its
native ingester. Open the Web Console at http://localhost:9000 and run the
queries in `queries.sql`.

### rosbridge path

Start the robots without their native ingesters, each recording a rosbag,
then the central ingester:

```bash
NATIVE_INGEST=false RECORD_BAG=true docker compose --profile bridge up -d
```

Each robot writes its recordings to `bags/robot-0N` in this folder, which
stands in for the robot's own disk. See
[Recovering a network drop](#recovering-a-network-drop) for filling a gap
from them.

Each robot's rosbridge is also published on your machine, on ports 9091 to
9095, so you can run the central ingester outside Docker instead:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python rosbridge_ingest.py \
  --robot robot_01=localhost:9091 --robot robot_02=localhost:9092 \
  --robot robot_03=localhost:9093 --robot robot_04=localhost:9094 \
  --robot robot_05=localhost:9095
```

Run one path at a time against the default tables. Both use the same DEDUP
keys, so running both writes each reading once, but `received_at` then holds
whichever path wrote it last. To compare the paths side by side, create a
second set of tables with `python tables.py --table-prefix bridge_` and start
the central ingester with `--table-prefix bridge_`.

### Options

Both ingesters take:

| Option | Effect |
| --- | --- |
| `--conf` | QuestDB connect string. Default: `$QDB_CLIENT_CONF`, or `ws::addr=localhost:9000;` (the native ingester adds `lazy_connect=on;`) |
| `--table-prefix` | Prefix for table names. Default: `robot_` |
| `--flush-interval` | Seconds between flushes, so between commits. Default: 1 |

`native_ingest.py` also takes `--robot-id` (default `$ROBOT_ID`).
`rosbridge_ingest.py` takes `--robot robot_id=host:port` once per robot, or a
comma-separated list in `$ROBOTS`.

On each robot, `robot.launch.py` takes `native_ingest:=true|false` and
`record_bag:=true|false`, set in Compose by `NATIVE_INGEST` (default `true`)
and `RECORD_BAG` (default `false`).

The robots connect with
`ws::addr=questdb:9000;lazy_connect=on;sf_dir=/var/lib/telemetry;`:

- `lazy_connect=on` lets a robot start collecting even when QuestDB is
  unreachable.
- `sf_dir` keeps rows the server hasn't acknowledged on the robot's disk, so
  they survive a restart of the ingester. Without it they're kept in memory.
  See
  [store-and-forward](https://questdb.com/docs/high-availability/store-and-forward/when-to-use/)
  in the QuestDB docs.

For QuestDB Enterprise, add credentials to the connect string, for example
`wss::addr=questdb.example.com:9000;token=<token>;`. The robots only write
rows, so their token needs no permission to create tables.

### Stop it

```bash
docker compose --profile bridge down
```

Add `-v` to also delete the `ros2-questdb-data` volume with the data. The
robots' recordings stay in `bags/`; delete that folder when you no longer need
them.

## Tables

`tables.py` creates the tables once, before the robots start:

| Table | One row per | Columns |
| --- | --- | --- |
| `robot_odom` | `Odometry` message | `x`, `y`, `yaw`, `linear_vel`, `angular_vel` |
| `robot_imu` | `Imu` message | `accel_x/y/z`, `gyro_x/y/z` |
| `robot_battery` | `BatteryState` message | `status`, `voltage`, `current`, `percentage`, `temperature` |

Every table also has:

- `ts`, the ROS header stamp, as the designated timestamp, in nanoseconds
  (`TIMESTAMP_NS`).
- `robot_id`, from the ingester's configuration, as a `SYMBOL`.
- `received_at`, the time the ingester received the message. It's there to
  measure delivery latency; drop it if you don't need it.

Tables are partitioned by day, keep 7 days of data (`TTL 7 DAYS`) and
deduplicate on `(ts, robot_id)`. Because rows carry the robot's own
timestamp, replaying a rosbag, or resending a backlog after a network drop,
rewrites the same rows instead of adding duplicates.

The header stamp comes from each robot's own clock, so keep the robots'
clocks synchronised, with NTP or chrony, or readings from different robots
won't line up.

## Queries

`queries.sql` has:

- the latest battery reading and position for every robot (`LATEST ON`)
- trajectories downsampled from 20 Hz to 1 Hz (`SAMPLE BY`)
- vibration per robot per minute, where `robot_03` stands out
- stalls: high motor current while the robot is not moving, matching 1 Hz
  battery readings to 20 Hz odometry with `ASOF JOIN`
- distance travelled per robot, with `lag()`
- time spent charging per robot
- delivery latency per robot, from header stamp to ingester
- a 1-second IMU rollup as a materialized view
- a one-row-per-robot latest battery view, with `EXPIRE ROWS KEEP LATEST`

## Dashboard

`dashboard.json` is a Web Console notebook that works as a live dashboard: a
fleet map, battery levels, vibration per robot, motor current, stalls and
delivery latency, each refreshing every few seconds. To open it, go to
http://localhost:9000, open the menu on the right of the tab bar, choose
**Import tabs** and pick the file.

## Commits, out-of-order rows and merge-append

Each flush becomes one commit per table. Every commit has a fixed cost, so
QuestDB prefers fewer, bigger commits to many small ones. The ingesters flush
once a second, so a reading can take up to a second to become queryable.

Both ingesters connect with `auto_flush="off"`. Otherwise the QuestDB Python
client also flushes by itself whenever 600 rows are waiting, which a central
ingester for fifty robots reaches several times a second.

When several writers feed one table, their commits interleave: a commit from
`robot_02` often starts just behind the newest row `robot_01` already wrote.
QuestDB merges such out-of-order rows into place, which rewrites data already
on disk. The compose file turns on
[merge-append partitions](https://questdb.com/docs/concepts/merge-append-partitions/)
(`cairo.o3.partition.merge.append.enabled=true`), which writes those rows
without rewriting the rest of the partition.

We measured five robots on the native path for three minutes per setting,
with QuestDB's worker idle thresholds lowered (see
[Idle workers and CPU](#idle-workers-and-cpu)).
Write amplification is the number of rows QuestDB writes to disk per row
committed, read from the `table_write_amp_*` columns of `tables()`:

| Native path, 5 robots | Flush every 100 ms, merge-append on | Flush every 1 s, merge-append off | Flush every 1 s, merge-append on |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 5 | 5 |
| IMU write amplification, p50 / p99 | 760 / 1,632 | 612 / 1,208 | 68 / 163 |
| Odometry write amplification, p50 / p99 | 2,304 / 8,096 | 612 / 1,208 | 304 / 812 |
| QuestDB CPU | about 47% | about 20% | about 12% |

The central rosbridge ingester is a single writer: one commit per table per
second carries every robot's rows, and most commits are plain appends.

| Merge-append on | Native, 5 writers, flush every 1 s | rosbridge, 1 writer, flush every 1 s | rosbridge, 1 writer, flush every 100 ms |
| --- | --- | --- | --- |
| Commits per second, per table | 5 | 1 | 10 |
| IMU write amplification, p50 / p99 | 68 / 163 | 1.0 / 26 | 1.0 / 1.0 |
| Odometry write amplification, p50 / p99 | 304 / 812 | 1.0 / 1.0 | 1.0 / 1.0 |
| QuestDB CPU | about 12% | about 7% | about 10% |

With a single writer, rows from different robots mostly arrive in order, so
the central ingester can commit ten times a second for less than five robots
flushing once a second each cost QuestDB.

With fifty robots, 6,050 messages per second, flushing every second:

| Fifty robots, merge-append on unless noted | Native, 50 writers | Native, 50 writers, merge-append off | rosbridge, 1 writer |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 50 | 1 |
| IMU write amplification, p50 / p99 | 74 / 164 | 2,928 / 7,616 | 1.0 / 5.0 |
| Odometry write amplification, p50 / p99 | 392 / 816 | 5,856 / 12,160 | 1.0 / 14 |
| QuestDB CPU | about 56% | about 140% | about 8% |

QuestDB pays per commit, not per row: fifty robots flushing once a second
cost about as much as five robots flushing every 100 ms, because both make 50
commits per second per table.

CPU figures are `docker stats` samples, where 100% is one core. With the
default idle thresholds, the same runs read several times higher, because
idle workers spin between commits: about 375% for five robots flushing every
100 ms, and about 51% flushing every second.

## Recovering a network drop

Neither path loses data when a robot drops off the network. What differs is
what it takes to get the missing rows into QuestDB.

### Native: the client resends the backlog

We disconnected `robot_02` from the Docker network for 76 seconds, with both
paths running, each writing its own set of tables, and counted its IMU rows:

| Path | `robot_02` IMU rows over the 133 seconds around the drop | Other robots |
| --- | --- | --- |
| Native | 13,324 | 13,324 to 13,325 |

The native ingester kept collecting while it was offline and sent the backlog
when the network came back, with nothing else involved.

### rosbridge: backfill from the robot's rosbag

rosbridge doesn't keep messages for a client it can't reach. During the drop
it logged `Write queue full, dropping outgoing message` 99 times, and after
the network came back it took a while to resume, so QuestDB's gap is longer
than the outage itself. The central ingester doesn't notice either: it keeps
reporting every robot as connected.

The robot still has the data when it runs with `record_bag:=true`
(`RECORD_BAG=true` in Compose). Next to rosbridge, it runs

```bash
ros2 bag record --max-bag-duration 30 --topics /odom /imu /battery
```

in `/var/lib/rosbags`, starting a new folder at every launch and a new file
every 30 seconds. Only finished files can be read, so a shorter split means a
gap can be filled sooner.

Once the robot is back on the network, copy its finished files somewhere
`rosbag_backfill.py` can read them, and run it. In this example the robots'
recordings are already in `bags/robot-0N`, so:

```bash
docker compose run --rm backfill --robot-id robot_02 --bag-dir /bags/robot-02
```

or, outside Docker:

```bash
.venv/bin/python rosbag_backfill.py --robot-id robot_02 --bag-dir bags/robot-02
```

The script:

1. Skips any file the recorder is still writing.
2. Asks QuestDB where the robot's IMU rows have gaps longer than
   `--min-gap-ms` (default 1000) during the recorded period, with `lag()`:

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

3. Reads only the files that overlap a gap, in recording order, and writes the
   `/odom`, `/imu` and `/battery` messages that fall in a gap, with the same
   mapping as `rosbridge_ingest.py`. It commits once per file, so each commit
   holds one sorted run of rows. Filling a gap in the past is an out-of-order
   write anyway, and sorted runs keep it as cheap as it can be. Reading the
   files by name would put `_10` before `_2` and make it more expensive.

The rows carry their ROS header stamp and the tables deduplicate on
`(ts, robot_id)`, so running it again is harmless: a second run finds no gaps
and writes nothing. It takes the same `--conf` and `--table-prefix` options as
the ingesters.

We ran the drop test again locally with recording on, on the rosbridge path
only, over a window of 196 seconds around a 76-second drop:

| `robot_02` | IMU rows | `robot_01`, never dropped |
| --- | --- | --- |
| Before the backfill | 6,575 | 16,065 |
| After the backfill | 16,061 | 16,065 |

QuestDB's gap was 95 seconds: rosbridge resumed `robot_02` about 28 seconds
after the network came back. The backfill wrote 11,478 rows across the three
tables in 1.6 seconds, including the container start.

Recordings use about 3 MB a minute per simulated robot, and `ros2 bag record`
never deletes old files. On a real robot, delete the folders once they've
been backfilled or are older than the longest outage you care about, or
compress them with `--storage-preset-profile zstd_fast`.

### The trade-off

| | Native | rosbridge |
| --- | --- | --- |
| On the robot | QuestDB client, token | rosbridge, rosbag recorder |
| After a network drop | Resends the backlog by itself | Backfill from the robot's rosbag files |
| Cost on QuestDB | Higher, every robot is a concurrent writer | Lowest, one writer for the fleet |

The native path recovers on its own. The rosbridge path needs disk on each
robot for the recordings, a way to copy finished files off the robot, and a
check that notices when a robot goes quiet and runs the backfill. The gap
query above is that check.

## Fleets of hundreds of robots or more

Every QWP client holds an HTTP connection to QuestDB, and every connection
writing to a table needs one of that table's WAL writers. With one native
ingester per robot, two QuestDB defaults stop the fleet at a few hundred
robots:

| Setting | Default | What it limits |
| --- | --- | --- |
| `http.net.connection.limit`, `http.net.active.connection.limit` | 256 | Open connections |
| `cairo.wal.writer.pool.max.segments` | 10 | WAL writers per table; ran out between 250 and 500 robots |

Raise them in `server.conf`, or with these environment variables on the
`questdb` service in `docker-compose.yml`, and restart QuestDB:

```yaml
    environment:
      QDB_HTTP_NET_CONNECTION_LIMIT: "10000"
      QDB_HTTP_NET_ACTIVE_CONNECTION_LIMIT: "10000"
      QDB_CAIRO_WAL_WRITER_POOL_MAX_SEGMENTS: "200"
```

With many robots writing continuously, also lower the worker idle thresholds
described in [Idle workers and CPU](#idle-workers-and-cpu), or QuestDB's CPU
reads near full even at light load.

QuestDB logs every commit at the default INFO level. With thousands of small
commits a second, that alone keeps a thread busy. Raising the console log
level to ERROR saved about a core at 1,000 robots, and kept the queue of
pending commits at 1,500 robots in the tens instead of the hundreds:

```yaml
      QDB_LOG_W_STDOUT_LEVEL: "ERROR"
```

Past that, the cost is the commits: every robot commits to every table each
time it flushes. On an 8-vCPU QuestDB, the direct path kept up with 1,500
robots flushing once a second. At 2,000 it still stored every row, with about
two seconds of commits queued.

The rosbridge path goes much further, because a central writer turns many
robots' data into one commit: four central writers kept up with 50,000
simulated robots, 6 million rows per second. A single `rosbridge_ingest.py`
won't read that many robots on its own, so at that scale run several, each
with its own `--robot` list for part of the fleet.

Past 50,000 robots, the limit was the IMU table: QuestDB writes each table's
commits on one thread, and the IMU table carries 83% of the rows. Splitting
the fleet across more than one set of tables, for example one set per site
or robot model, lets several threads share that work. With two sets, 70,000
robots kept up at 8.45 million rows per second, with the disk 99% busy.
Fleet-wide queries then read every set, with `UNION ALL` or a view. The
[load test](#load-test) measures all of this.

## Load test

Five simulated robots send 605 messages per second, which barely registers on
QuestDB. `load_test.py` replaces the robots with a synthetic fleet that can
be tens of thousands of robots big, to find where QuestDB stops keeping up.
It runs no ROS: it writes rows straight to QuestDB, with the same rates per
robot as the simulator (100 Hz IMU, 20 Hz odometry, 1 Hz battery, 121 rows per
second in all) and with each robot's clock a few milliseconds off, so rows
from different robots interleave as they do in a real fleet. Each flush sends
the data since the previous one, and is one commit to each of the three
tables.

It has two shapes of writer:

| `--mode` | Writers | Like |
| --- | --- | --- |
| `robots` | One connection per robot, each flushing its own data once a second, or every `--flush-interval` seconds | The native ingester on every robot |
| `central` | A few connections, each flushing one second of data for its share of the fleet every second | A central ingester or gateway |

In `robots` mode every robot flushes at its own random moment within the
interval, as robots that booted at different times would, so flushes are
spread over time instead of arriving all at once.

It writes `load_odom`, `load_imu` and `load_battery`, which it creates if
needed, so it never touches the `robot_` tables.

### Run the load test

With QuestDB from this compose file, and the robots stopped so they don't add
their own load:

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
| `--mode` | `robots` or `central`, as above |
| `--robots` | Size of the fleet |
| `--workers` | Writer processes; the fleet is split evenly between them. Default: 4 |
| `--duration` | Seconds to run. Default: 120 |
| `--conf` | QuestDB connect string. Default: `$QDB_CLIENT_CONF`, or `ws::addr=localhost:9000;` |
| `--table-prefix` | Prefix for table names. Default: `load_` |
| `--flush-interval` | `--mode robots` only: seconds between each robot's flushes. Default: 1 |
| `--first-robot` | Number of the first robot, to split one fleet across several load generators. Default: 0 |

`--mode robots` with more than about 250 robots needs the server settings in
[Fleets of hundreds of robots or more](#fleets-of-hundreds-of-robots-or-more)
raised first, or QuestDB rejects the extra connections and writers.

For a real measurement, run the load test on a different machine from
QuestDB, as we did. Generating the data takes CPU too: `--mode robots` builds
every row in Python, and used about 80% of a 64-vCPU machine at 1,000 robots.
For bigger fleets, split them across machines with `--robots` and
`--first-robot`, for example `--robots 1000 --first-robot 0` on one and
`--robots 1000 --first-robot 1000` on the other.

### Read the results

Start a step, give it 30 seconds to settle, and watch three things while it
runs.

How far behind schedule each writer is, which `load_test.py` prints once a
second. In `robots` mode it's how late the writer's slowest flush in that
second finished:

```text
writer 0: 188 ms behind
writer 1: 197 ms behind
```

A steady number below a second is fine. A number that keeps growing means
the writer can't keep up with its flushes. In `central` mode, each write
returns only once QuestDB has committed it, so this also includes QuestDB's
time to commit.

Whether QuestDB applies commits as fast as they arrive:

```sql
SELECT name, sequencerTxn - writerTxn AS pending_commits
FROM wal_tables()
WHERE name LIKE 'load_%';
```

A few pending commits come and go. A number that keeps growing means QuestDB
is falling behind.

How many rows actually arrive, over the last minute, leaving out the newest
ten seconds that may still be on their way:

```sql
SELECT count() / 60 AS imu_rows_per_s, count_distinct(robot_id) AS robots
FROM load_imu
WHERE ts IN '$now-70s..$now-10s';
```

Expect 100 IMU rows per second per robot. For QuestDB's CPU, use
`docker stats ros2-questdb-db`, and for its disk, `iostat` on the host.

Increase `--robots` step by step until one of the three stops holding. To
start each step from empty tables, drop them first:

```sql
DROP TABLE load_imu;
DROP TABLE load_odom;
DROP TABLE load_battery;
```

### What we measured

QuestDB 10.2.0 on an AWS m8ib.2xlarge (8 vCPUs, 32 GB), with its data on a
gp3 volume at the gp3 maximum of 80,000 IOPS and 2,000 MiB/s, and the load
test on c7i.16xlarge machines in the same availability zone. Each step ran on
empty tables, with the idle thresholds lowered (see
[Idle workers and CPU](#idle-workers-and-cpu)), and was measured for 90
seconds after 40 seconds of warm-up. Disk writes are `iostat` samples on the
QuestDB host.

`--mode central --workers 4`:

| Robots | Rows per second | QuestDB CPU | Disk writes | Pending commits | Result |
| --- | --- | --- | --- | --- | --- |
| 40,000 | 4.83 million | about 1.7 cores | about 1,130 MB/s | 0 | Kept up |
| 50,000 | 6.06 million | about 2.3 cores | about 1,300 MB/s | 0 | Kept up |
| 60,000 | 7.16 of 7.26 million | about 2.6 cores | about 1,430 MB/s | IMU 4 to 15 | Falling behind slowly |
| 70,000 | 7.48 of 8.47 million | about 3.2 cores | about 1,250 MB/s | IMU 56 to 164 | Falling behind |

Past 50,000 robots the IMU table fell behind while the other two didn't,
with the disk and most of the CPU still free. The fleet was then split across
two sets of tables, `load_a_` and `load_b_`, by running two load generators
with `--robots`, `--first-robot` and `--table-prefix`, two writers each:

| Robots, two sets of tables | Rows per second | QuestDB CPU | Disk writes | Pending commits | Result |
| --- | --- | --- | --- | --- | --- |
| 70,000 | 8.45 million | about 2.7 cores | about 1,670 MB/s | About 10, steady | Kept up, disk 99% busy |
| 80,000 | 9.47 of 9.68 million | about 3.5 cores | about 1,640 MB/s | Under 15 | Writers falling behind, disk 99% busy |

`--mode robots --workers 32`, with the connection and WAL writer limits
raised. Up to 1,000 robots from one load generator, and from two above that.
Commits per second are measured, from `wal_tables()`:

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

The 2,000-robot, 1 s step ran for three minutes from the moment the writers
started, to check that its queue didn't grow: it held at about two seconds'
worth of commits, and QuestDB applied every row and every commit as fast as
they arrived. Its low write amplification is a side effect of that queue:
QuestDB applies a backlog of commits together, as one sorted block. The disk
wrote under 130 MB/s in every `--mode robots` step, so the limit there is the
work QuestDB does per commit, not the hardware.

Flushing every 10 seconds sends the same rows in a tenth of the commits, but
each commit reaches 10 seconds back, behind rows other robots already wrote,
so more of it is out of order. Write amplification rose accordingly, and at
2,000 robots it cost more CPU than flushing every second.

### Idle workers and CPU

QuestDB's worker threads spin for a while before sleeping when they run out of
work. With commits arriving continuously, they rarely get to sleep, so with
the default settings QuestDB's CPU reads several times higher than the work
needs: about 375% instead of 47% for five robots flushing every 100 ms, and
about 51% instead of 12% flushing every second. Lowering the idle thresholds
lets them sleep sooner, which gave all the figures above:

```bash
QDB_SHARED_WORKER_NAP_THRESHOLD=100        # default 7000
QDB_SHARED_WORKER_SLEEP_THRESHOLD=1000     # default 10000
QDB_WAL_APPLY_WORKER_NAP_THRESHOLD=100     # default 7000
QDB_WAL_APPLY_WORKER_SLEEP_THRESHOLD=1000  # default 10000
```

## About the numbers

QuestDB 10.2.0 ran on an AWS m8ib.2xlarge (8 vCPUs, 32 GB) with a gp3 volume
at 80,000 IOPS and 2,000 MiB/s, and the robots on a c7i.16xlarge in the same
availability zone. The load test figures used the setup described in
[What we measured](#what-we-measured). We
measured without the materialized views from `queries.sql`, which add the
work of refreshing them on every commit. CPU figures are `docker stats`
samples, where 100% is one core, all measured with the worker idle thresholds
lowered (see [Idle workers and CPU](#idle-workers-and-cpu)). Your numbers
will differ, so measure your own setup.
