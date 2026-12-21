# Robot telemetry over MQTT, OPC UA and RTDE into QuestDB

Code for the QuestDB blog post
[Robot telemetry over MQTT, OPC UA and RTDE into QuestDB](https://questdb.com/blog/robot-cell-telemetry-mqtt-opcua-questdb/).

The cell has three arms, each collected over a different protocol:

| Arm | Protocol | Path to QuestDB | Table |
| --- | --- | --- | --- |
| Palletizer, `abb-pal-01` (simulated) | MQTT, flat JSON | Mosquitto, then Apache Iggy: MQTT source, a persistent stream, QuestDB sink | `palletizer` |
| Machine-tending arm, `abb-tend-01` (simulated) | OPC UA, laid out as OPC UA Robotics (OPC 40010-1) | `opcua_ingest.py`, an OPC UA client | `robot_nodes` |
| Universal Robots UR5e, `ur5e-01`, in URSim | RTDE, Universal Robots' own protocol | `rtde_ingest.py`, an RTDE client | `arm_state` |

Everything writes to QuestDB over the QuestDB Wire Protocol (QWP), and every
row carries the time the controller took the reading, not the time it
reached the database.

The two ABB arms are simulators. They follow what ABB documents: its IoT
Gateway publishes controller data to an MQTT broker in a format you set with
templates, and the Embedded OPC UA Server on OmniCore controllers follows
OPC UA Robotics. The message format and the values are ours. The UR5e runs
in [URSim](https://hub.docker.com/r/universalrobots/ursim_e-series),
Universal Robots' simulator, which runs the real controller software.

## What's inside

| File | Purpose |
| --- | --- |
| `docker-compose.yml` | QuestDB, the arms, Mosquitto, Iggy, the adapters and URSim |
| `tables.py` | Table definitions, and a script that creates the tables |
| `palletizer_sim.py` | Simulated palletizer publishing its state over MQTT |
| `mosquitto/mosquitto.conf` | Broker configuration |
| `iggy/connectors.toml` | Iggy connectors runtime configuration |
| `iggy/connectors/mqtt_source.toml` | Iggy MQTT source: broker, subscriptions, session |
| `iggy/connectors/questdb_sink.toml` | Iggy QuestDB sink: table, timestamp, symbol columns, delivery guarantee |
| `mqtt_ingest.py` | The other way to collect MQTT: one Python process with an MQTT client and a QuestDB client |
| `tending_arm_sim.py` | Simulated robot controller with an OPC UA server in the OPC UA Robotics layout |
| `opcua_ingest.py` | OPC UA client writing every change to QuestDB |
| `arm_driver.py` | Powers the UR arm on and starts a pick-and-place program |
| `rtde_ingest.py` | RTDE client writing every UR arm sample to QuestDB |
| `queries.sql` | Example queries |
| `dashboard.json` | Web Console dashboard: arm states, motor temperatures and warming rates, palletizer output, UR5e currents |

## The cell

- **abb-pal-01**, a four-axis palletizer, publishes flat JSON to
  `cell/abb-pal-01/state` ten times a second: controller state, operating
  mode, program state, speed, cycle count, layer, tool speed, and its joint
  positions and motor temperatures as arrays. It stacks a box every six
  seconds, ten a layer and five layers a pallet, then waits 25 seconds for
  an empty pallet. Every four minutes someone walks into its area, and the
  controller sits in a guard stop for 20 seconds.
- **abb-tend-01**, a six-axis machine-tending arm, exposes its state on an
  OPC UA server, with the browse names and layout of OPC UA Robotics,
  simplified (no type definitions): axis positions and speeds, motor
  temperatures and load, speed override, task program, operational mode and
  safety stops. It loads and unloads a machine tool every 14 seconds. Every
  five minutes the machine's door opens and the arm goes into a protective
  stop for ten seconds. Its third axis's motor is wearing: it runs hotter
  than the others and keeps warming, about 12 degrees an hour.
- **ur5e-01** runs a pick-and-place loop in URSim, and every fifth part is
  heavier, so the shoulder current rises on those cycles. `rtde_ingest.py`
  reads joint positions, velocities, currents and temperatures, the tool
  pose and force, and the robot and safety modes, 125 times a second.

## Run it

```bash
docker compose up -d
```

The first run builds a small Python image for the simulators and adapters,
and pulls the rest, about 3 GB on disk, most of it URSim. Iggy runs from its
published images (see [Iggy](#mqtt-through-apache-iggy)).

URSim is an x86-64 image. On Apple silicon Docker runs it under emulation:
it takes a few minutes to boot, and its controller runs slower than real
time. `rtde_ingest.py` copes with both, see
[The controller's clock](#the-controllers-clock). If PolyScope doesn't come
up, `docker compose restart ursim` usually fixes it.

Then:

- Web Console: http://localhost:9000. Paste the queries from `queries.sql`.
- Dashboard: import `dashboard.json`, see [Dashboard](#dashboard).
- PolyScope, the UR arm's own interface: http://localhost:6080/vnc.html
- Iggy's HTTP API: http://localhost:3000

Stop everything with `docker compose down`, and add `-v` to delete the data.

## Dashboard

`dashboard.json` is a dashboard for the whole cell, built in the QuestDB
Web Console: the state of each arm over time, the machine tender's motor
temperatures and how fast each motor is warming, the palletizer's boxes and
guard stops per minute, and the UR5e's shoulder and elbow current peaks.

To open it:

1. Go to the Web Console at http://localhost:9000.
2. Open the menu at the right end of the editor's tab bar.
3. Choose **Import tabs** and pick `dashboard.json` from this folder.

It opens as a new tab, refreshes every 5 seconds and shows the last 30
minutes. Give the cell a few minutes to run first, so the charts have data.

![The robot cell dashboard in the QuestDB Web Console: arm states, machine tender motor temperatures and warming rates, palletizer boxes and guard stops, UR5e shoulder and elbow current peaks](images/robot-cell-dashboard.webp)

## Tables

```sql
-- MQTT: one row per message. Per-axis values are DOUBLE[] arrays.
CREATE TABLE palletizer (
    ts TIMESTAMP_NS, robot_id SYMBOL, controller_state SYMBOL,
    op_mode SYMBOL, program_state SYMBOL, speed_ratio DOUBLE,
    cycle_count DOUBLE, layer DOUBLE, tcp_speed DOUBLE,
    joint_pos DOUBLE[], motor_temp DOUBLE[]
) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
DEDUP SKIP KEYS(ts, robot_id);

-- OPC UA: one narrow row per changed value.
CREATE TABLE robot_nodes (
    ts TIMESTAMP_NS, robot_id SYMBOL, component SYMBOL, variable SYMBOL,
    value DOUBLE, text VARCHAR, quality SYMBOL, received_at TIMESTAMP_NS
) TIMESTAMP(ts) PARTITION BY DAY TTL 7 DAYS
DEDUP UPSERT KEYS(ts, robot_id, component, variable);

-- RTDE: one row per sample. Per-joint values are DOUBLE[] arrays of six.
CREATE TABLE arm_state (
    ts TIMESTAMP_NS, robot_id SYMBOL, robot_mode SYMBOL, safety_mode SYMBOL,
    program_running BOOLEAN, speed_scaling DOUBLE,
    joint_pos DOUBLE[], joint_vel DOUBLE[], joint_current DOUBLE[],
    joint_temp DOUBLE[], tcp_pose DOUBLE[], tcp_force DOUBLE[],
    received_at TIMESTAMP_NS
) TIMESTAMP(ts) PARTITION BY DAY TTL 3 DAYS
DEDUP UPSERT KEYS(ts, robot_id);
```

Each table is shaped like its source. An MQTT message is a whole reading, so
one message is one row. OPC UA reports one value at a time, so the natural
table is narrow, and `PIVOT` turns it wide at query time. RTDE sends fixed
records with per-joint vectors, which map to arrays.

Every table deduplicates. MQTT at QoS 1, a retried Iggy batch and a client
resending after a reconnect can all deliver a reading twice, and the DEDUP
keys keep one copy.

## MQTT through Apache Iggy

[Apache Iggy](https://iggy.apache.org) is a persistent message streaming
platform. Its connectors runtime loads plugins, and two of them make a
pipeline with no code:

- the **MQTT source** subscribes to `cell/+/state` and appends each message
  to the `cell/robot-state` Iggy topic. It acknowledges a QoS 1 message to
  the broker only after Iggy has stored it.
- the **QuestDB sink** reads the topic and writes each JSON message as a row,
  over QWP. With `guarantee = "at_least_once"`, it stores its position in the
  topic only after QuestDB has acknowledged the rows, and sends a failed
  batch again.

The sink settings that matter here:

```toml
[plugin_config]
connection_string = "ws::addr=questdb:9000;"
table = "palletizer"
timestamp_source = "payload"   # the reading's own time, from the message
timestamp_field = "ts"
timestamp_unit = "nanos"
symbol_columns = ["robot_id", "controller_state", "op_mode", "program_state"]
include_stream_column = false
include_topic_column = false
```

The sink maps JSON as it comes: numbers to `DOUBLE`, arrays of numbers to
`DOUBLE[]`, and a nested object to a `VARCHAR` holding its JSON text. The
payload timestamp must be a number. That's why the palletizer's message is
flat with a nanosecond `ts`. Messages with nested objects and text
timestamps, such as VDA 5050 state messages from mobile robots, need
flattening before the sink, or a small adapter like `mqtt_ingest.py`.

The QuestDB sink first shipped in
[apache/iggy-connectors](https://github.com/apache/iggy-connectors)
`0.7.0-edge.1`, an edge release. The compose file runs two published images:

- `apache/iggy-connect:0.7.0-edge.1`, the full connectors image, with every
  plugin in `/usr/local/lib`. The `path` in each connector file points there.
- `apache/iggy:0.10.1-edge.4`, the first server image built from the Iggy
  core those connectors use. It listens on `127.0.0.1` by default, so the
  compose file sets `IGGY_TCP_ADDRESS` and `IGGY_HTTP_ADDRESS` to
  `0.0.0.0`, which lets the connectors reach it from their own container.

### Or a Python subscriber

`mqtt_ingest.py` is the other common way: one process with an MQTT client and
a QuestDB client. It writes the same table. To run it instead of Iggy:

```bash
docker compose stop iggy-connect
docker compose --profile python-mqtt up -d mqtt-ingest
```

Three settings keep it from losing messages: QoS 1 with a persistent session,
so the broker keeps messages while the process is down; manual
acknowledgements, sent only after QuestDB has confirmed the flush that
carried the message; and the table's DEDUP keys, for messages the broker
sends twice.

Acknowledging once per flush needs one more setting. By default, Mosquitto
sends a client at most 20 unacknowledged messages at a time, so with
acknowledgements once a second the script got about 20 messages a second.
After a 67-second restart, the backlog of 674 messages drained at that rate,
and the script took another 67 seconds to catch up with the live stream. The
script now connects with an MQTT 5 Receive Maximum of 10,000, and the same
restart caught up within 2 seconds, even with Mosquitto's defaults.
`mosquitto.conf` also raises `max_inflight_messages` on the broker, which
fixes the same stall for a client that doesn't set Receive Maximum: with
it, such a client caught up within 2 seconds after a 68-second restart.

What the script doesn't give you: a log of the messages to replay into
another table or a second consumer, and more than one process per
subscription without MQTT 5 shared subscriptions (`$share/group/topic`).

### The broker's queue is not a log

While a subscriber with a persistent session is away, Mosquitto queues its
QoS 1 messages, but only up to `max_queued_messages`, 1,000 by default. Past
that, it drops new messages for that client without telling anyone. In our
test, a subscriber that was away for 247 seconds came back to about its
first 1,000 messages, then a 145-second hole. At the palletizer's ten messages a
second, the default covers 100 seconds. That holds for Iggy's MQTT source as
well as for the script: the broker's queue covers the time until a message
reaches a consumer, and once it's in Iggy it's in a durable log.
`mosquitto.conf` raises the limit to 200,000, five and a half hours of the
palletizer. Size it for the longest outage you want to survive, and watch
broker memory.

## OPC UA

OPC UA Robotics puts a robot under a `MotionDeviceSystem` object, with its
motion devices, axes, power trains, controllers and safety states, and keeps
each component's live values in a `ParameterSet`. `opcua_ingest.py` finds
every `MotionDeviceSystem` under `DeviceSet`, walks its tree, subscribes to
every variable in every `ParameterSet` (39 for this arm), and writes a row
per data change. The server samples the variables every 100 ms and sends
only what changed.

Each row is timestamped with the OPC UA source timestamp, the time the
controller says the value changed. `received_at` keeps the arrival time.
Numbers and booleans go to `value`, strings to `text`, and the
`OperationalMode` and `ExecutionMode` enumerations to both, as the number
and its name.

For OPC UA without code, see
[questdb/opcua-questdb-telegraf](https://github.com/questdb/opcua-questdb-telegraf).

## Universal Robots over RTDE

RTDE (Real-Time Data Exchange) streams the fields a client asks for, at up to
500 Hz on e-Series arms, on TCP port 30004. `rtde_ingest.py` uses Universal
Robots' [Python client](https://github.com/UniversalRobots/RTDE_Python_Client_Library),
asks for 125 samples a second, and writes one row per sample.

### The controller's clock

RTDE's `timestamp` field is seconds since the controller started. The
adapter places each sample by that clock, so the spacing between samples is
the robot's, not that of packet arrival, and maps it onto the wall clock:
it anchors at the first sample, measures the controller clock's rate against
the wall clock every 10 seconds, and follows it. On real hardware the rate
stays within parts per million of 1. Under emulation on Apple silicon, URSim
ran at 80 to 95% of real time, and without the rate correction the arm's rows
fell about 13 seconds further behind the rest of the cell every minute. With
it, they stay within about 100 ms of arrival.

## What we measured

All on one laptop (Apple silicon, Docker Desktop), running this compose file
as it is.

| Test | Result |
| --- | --- |
| QuestDB stopped for 32 s, then started | No gaps in any table across the outage, every row distinct. Over 92 s: palletizer 923 rows, largest gap 117 ms; tending arm axis 1 position 902 rows, largest gap 238 ms, 27 s before the outage, where the simulated controller updated late and the position values continue without a jump; UR5e 10,395 rows, largest gap 17 ms. |
| Iggy connectors runtime stopped for 122 s (about 1,200 messages) | Mosquitto kept the messages for the MQTT source's session. `palletizer` had 2,065 rows and 2,065 distinct timestamps over 207 s, largest gap 123 ms. |
| Python subscriber away for 247 s, Mosquitto defaults | About the first 1,000 messages came back, then a 145-second hole. |
| Python subscriber away for 247 s, this example's `mosquitto.conf` | All 2,474 messages came back within 2 s, no gap, every row distinct. |
| Python subscriber stopped for 67 s, Mosquitto defaults, no Receive Maximum | No gap, but the 674-message backlog drained at about 20 a second, and catching up took 67 s. |
| The same, with Receive Maximum 10,000 | Caught up within 2 s, no gap. |
| Stopped for 68 s, no Receive Maximum, this example's `mosquitto.conf` | Caught up within 2 s, no gap. |

The adapters without a durable log, `opcua_ingest.py` and `rtde_ingest.py`,
came through the QuestDB outage because the QuestDB client keeps unacknowledged
rows and sends them again when the server is back. Add `sf_dir` to the
connection string to keep them on disk across an adapter restart too.

## Rates

| Source | Rows per second | Rows per day |
| --- | --- | --- |
| Palletizer, MQTT | 10 | 864,000 |
| Tending arm, OPC UA | about 126 (12 axis values at 10 Hz, 12 motor values at 1 Hz) | about 10.9 million |
| UR5e, RTDE at 125 Hz | 125 | 10.8 million |

Under emulation on Apple silicon the UR5e wrote about 113 rows a second,
because URSim's controller runs slower than real time.
