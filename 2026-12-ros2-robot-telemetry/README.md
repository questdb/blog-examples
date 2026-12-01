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
  need no QuestDB client or credentials.

Both write the same tables, timestamped with each message's ROS header stamp.

## What's inside

| File | Purpose |
| --- | --- |
| `docker-compose.yml` | QuestDB, the table setup, five robots and the central rosbridge ingester |
| `robot.launch.py` | Everything that runs on one robot: the simulator, rosbridge and the native ingester |
| `robot_sim.py` | ROS 2 node standing in for a robot's drivers |
| `native_ingest.py` | ROS 2 node on the robot, writing its telemetry to QuestDB |
| `rosbridge_ingest.py` | Central client writing every robot's telemetry to QuestDB through rosbridge |
| `tables.py` | Table definitions, and a script that creates the tables |
| `queries.sql` | Example queries and materialized views |
| `dashboard.json` | A live fleet dashboard for the Web Console |
| `Dockerfile` | The robot image: ROS 2 Jazzy, rosbridge and the QuestDB Python client |
| `Dockerfile.bridge` | Python image for the central ingester and the table setup, with no ROS |
| `load_test.py` | Synthetic fleet, with no ROS, to find how much QuestDB can ingest |
| `Dockerfile.loadtest`, `requirements-loadtest.txt` | Python image for the load test |
| `ingest-paths.svg` | The diagram of the two paths above |

Tested with QuestDB 10.2.0, ROS 2 Jazzy, the `questdb` Python client 6.1.0 and
`roslibpy` 2.1.0, on Docker Desktop on Apple silicon. The ROS image is also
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

Start the robots without their native ingesters, then the central ingester:

```bash
NATIVE_INGEST=false docker compose --profile bridge up -d
```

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

Add `-v` to also delete the `ros2-questdb-data` volume with the data.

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

We measured five robots on the native path for three minutes per setting.
Write amplification is the number of rows QuestDB writes to disk per row
committed, read from the `table_write_amp_*` columns of `tables()`:

| Native path, 5 robots | Flush every 100 ms, merge-append on | Flush every 1 s, merge-append off | Flush every 1 s, merge-append on |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 5 | 5 |
| IMU write amplification, p50 / p99 | 628 / 1,624 | 604 / 1,208 | 72 / 164 |
| Odometry write amplification, p50 / p99 | 2,560 / 8,032 | 608 / 1,208 | 306 / 808 |
| QuestDB CPU | about 395% | about 88% | about 60% |

The central rosbridge ingester is a single writer: one commit per table per
second carries every robot's rows, and most commits are plain appends.

| Merge-append on | Native, 5 writers, flush every 1 s | rosbridge, 1 writer, flush every 1 s | rosbridge, 1 writer, flush every 100 ms |
| --- | --- | --- | --- |
| Commits per second, per table | 5 | 1 | 10 |
| IMU write amplification, p50 / p99 | 72 / 164 | 1.0 / 11 | 1.0 / 77 |
| Odometry write amplification, p50 / p99 | 306 / 808 | 1.0 / 1.0 | 1.0 / 1.0 |
| QuestDB CPU | about 60% | about 13% | about 47% |

With a single writer, rows from different robots mostly arrive in order, so
the central ingester can commit ten times a second and still cost QuestDB less
than five robots committing once a second each.

With fifty robots, 6,050 messages per second, flushing every second:

| Fifty robots, merge-append on unless noted | Native, 50 writers | Native, 50 writers, merge-append off | rosbridge, 1 writer |
| --- | --- | --- | --- |
| Commits per second, per table | 50 | 50 | 1 |
| IMU write amplification, p50 / p99 | 74 / 165 | 2,384 / 7,392 | 2.0 / 4.0 |
| Odometry write amplification, p50 / p99 | 390 / 816 | 5,184 / 12,096 | 1.0 / 5.0 |
| QuestDB CPU | about 445% | about 560% | about 16% |

QuestDB pays per commit, not per row: fifty robots committing once a second
cost about as much as five robots committing every 100 ms.

CPU figures are `docker stats` samples, where 100% is one core.

## Network drops

To see what each path does when a robot drops off the network, we
disconnected `robot_02` from the Docker network for 76 seconds, with both
paths running, each writing its own set of tables:

| Path | `robot_02` IMU rows over the 133 seconds around the drop | Other robots |
| --- | --- | --- |
| Native | 13,324 | 13,324 to 13,325 |
| rosbridge | 3,879 | 13,324 to 13,325 |

The native ingester kept collecting while it was offline and sent the backlog
when the network came back, so nothing was lost. The rosbridge path lost
everything `robot_02` published while it was unreachable: rosbridge doesn't
buffer for a client that isn't there, and logged
`Write queue full, dropping outgoing message` 99 times. The central ingester
didn't notice the outage either: it kept reporting all five robots connected.

So the choice between the paths is a trade-off. rosbridge keeps the robots
free of QuestDB clients and credentials, and costs QuestDB the least. The
native ingester costs more on the server, but loses nothing when a robot
drives through a Wi-Fi dead spot.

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

Past that, the cost is the commits: every robot commits to every table once a
second. A few central writers, each committing many robots' data at once, go
much further. The [load test](#load-test) measures both.

## Load test

Five simulated robots send 605 messages per second, which barely registers on
QuestDB. `load_test.py` replaces the robots with a synthetic fleet that can
be tens of thousands of robots big, to find where QuestDB stops keeping up.
It runs no ROS: it writes rows straight to QuestDB, with the same rates per
robot as the simulator (100 Hz IMU, 20 Hz odometry, 1 Hz battery, 121 rows per
second in all) and with each robot's clock a few milliseconds off, so rows
from different robots interleave as they do in a real fleet. Every second,
each writer sends the second that just ended and commits it.

It has two shapes of writer:

| `--mode` | Writers | Like |
| --- | --- | --- |
| `robots` | One connection per robot, each committing its own data once a second | The native ingester on every robot |
| `central` | A few connections, each committing one second of data for its share of the fleet | A central ingester or gateway |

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

`--mode robots` with more than about 250 robots needs the server settings in
[Fleets of hundreds of robots or more](#fleets-of-hundreds-of-robots-or-more)
raised first, or QuestDB rejects the extra connections and writers.

For a real measurement, run the load test on a different machine from
QuestDB, as we did. Generating the data takes CPU too: `--mode robots` builds
every row in Python, and used most of a 16-vCPU machine at 500 robots.

### Read the results

Start a step, give it 30 seconds to settle, and watch three things while it
runs.

How far behind real time each writer is, which `load_test.py` prints once a
second:

```text
writer 0: 188 ms behind
writer 1: 197 ms behind
```

A steady number below a second is fine. A number that keeps growing means
the writer can't send a second of data within a second. In `central` mode,
each write returns only once QuestDB has committed it, so this also includes
QuestDB's time to commit.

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

QuestDB 10.2.0 on an AWS m7i.2xlarge (8 vCPUs, 32 GB), with its data on a gp3
volume at 16,000 IOPS and 1,000 MB/s, and the load test on a c7i.4xlarge in
the same availability zone. Each step ran on empty tables, measured for 60
seconds after 30 seconds of warm-up.

`--mode central --workers 4`:

| Robots | Rows per second | QuestDB CPU | Disk writes | Result |
| --- | --- | --- | --- | --- |
| 20,000 | 2.42 million | about 2.3 cores | about 660 MB/s | Kept up |
| 30,000 | 3.63 million | about 3.1 cores | about 970 MB/s | Kept up |
| 40,000 | 4.84 million | about 3.9 cores | about 940 MB/s | Kept up, disk 98% busy |

`--mode robots --workers 16`, with the connection and WAL writer limits
raised:

| Robots | Rows per second | Commits per second | QuestDB CPU | Result |
| --- | --- | --- | --- | --- |
| 100 | 12,100 | 300 | about 0.7 cores | Kept up |
| 250 | 30,250 | 750 | about 1.1 cores | Kept up |
| 500 | 60,500 | 1,500 | about 2.2 cores | Kept up |
| 1,000 | 121,000 | 3,000 | all 8 cores | Fell behind |

With central writers, the disk was the limit, with half of the CPU idle. With
one writer per robot, the CPU was, at forty times fewer rows: a thousand
robots make 3,000 small commits a second.

## About the numbers

QuestDB 10.2.0 ran on an AWS m7i.2xlarge (8 vCPUs, 32 GB) with a gp3 volume,
and the robots on a c7i.4xlarge in the same availability zone. The load test
figures used the setup described in [What we measured](#what-we-measured). We
measured without the materialized views from `queries.sql`, which add the
work of refreshing them on every commit. CPU figures are `docker stats`
samples, where 100% is one core. Your numbers will differ, so measure your
own setup.
