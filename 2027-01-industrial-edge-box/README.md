# An industrial edge box from open source tools

A soft PLC, a SCADA/HMI and a QuestDB historian, the stack many OEMs and
integrators run on one Debian edge box, started with one command against a
simulated plant.

![The T-101 screen in FUXA: pump P-101 running, the tank level, flows, setpoints, alarm lamps, and a 30 minute trend read back from QuestDB](scada.webp)

```
plant (remote IO) ⇄ OpenPLC ── Modbus TCP ──> FUXA ── history ──> QuestDB <── Grafana
```

| Service        | What it is                                                                  |
| -------------- | --------------------------------------------------------------------------- |
| `plant`        | Simulated process: tank T-101, pump P-101, served as Modbus TCP remote IO   |
| `openplc`      | OpenPLC Runtime v4 running the Structured Text program in `plc/`            |
| `plc-loader`   | Compiles `plc/tank_control.st` with STruC++ and installs it on the runtime  |
| `questdb`      | QuestDB, the historian                                                      |
| `questdb-init` | Creates the history tables, with a retention period                         |
| `fuxa`         | FUXA SCADA/HMI; stores tag history in QuestDB with its native backend       |
| `fuxa-loader`  | Loads the generated FUXA project (devices, tags, alarms, screen)            |
| `grafana`      | Trend dashboard and alerts on the history                                   |

## Run it

You need Docker with Compose. Everything else runs in containers.

```bash
git clone https://github.com/questdb/blog-examples.git
cd blog-examples/2027-01-industrial-edge-box
docker compose up -d --build
```

The first run builds a few small images and takes a few minutes. Then open:

- SCADA screen: http://localhost:1881/view?name=T-101
- Grafana: http://localhost:3000 (view without logging in; `admin`/`admin` to edit)
- QuestDB web console: http://localhost:9000

Stop it with `docker compose down`, or `docker compose down -v` to delete the
history as well. History is kept for 30 days (`HISTORY_TTL` in
`compose.yaml`); FUXA writes about 75 MB a day.

This is a demo, not a hardened install. Every port is bound to localhost, the
passwords are demo defaults, and the FUXA and Node-RED editors have no login.
Don't expose it to a network as it is.

## The process

T-101 is a 2 m³ process water buffer tank. P-101 fills it from a well, and a
consumer draws water out with a demand that swings over a 15 minute cycle.

The PLC runs P-101 in auto between two level setpoints (start at 40 %, stop
at 80 %, both editable on the screen), with interlocks for the high-high level
switch, a motor overload trip and a pump that is commanded but does not start.

P-101's bearings wear over time: its running current climbs about 1 A per
hour at the same flow (`WEAR_PER_HOUR` in `compose.yaml`). That is the slow
trend the historian is there to catch.

## Alarms latch: press RESET

A tripped pump stays off until an operator acknowledges it. That is how a PLC
should behave, and it means the screen goes quiet after a trip: P-101 stops,
the tank drains, and nothing moves until someone presses **RESET**.

P-101 trips at random, on average once per 20 minutes of running
(`TRIP_MEAN_S` in `compose.yaml`; raise it for a demo you leave running). To
trip it on demand while it runs:

```bash
docker compose exec plant python plant.py trip
```

The FAULT lamp and the overload alarm light up, and the trip shows in the
trend. Press RESET to clear it and P-101 starts again.

## Querying the history

FUXA writes every tag on change, and at least once a second, into one narrow
table, `scada_history`, in engineering units (%, m³/h, A). `queries.sql` has
the queries to run in the QuestDB web console:

1. the latest value of every tag
2. one row per minute with level and flows side by side (`PIVOT`)
3. P-101 starts and run minutes per hour
4. P-101 running current every 10 minutes, and how fast it is climbing
5. every overload trip, decoded from the PLC's alarm word

## Grafana: alerts on the history

SCADA alarms watch live values: a level above a limit, a tripped motor. Some
problems only show in the history, so Grafana runs two alert rules against
QuestDB (`grafana/provisioning/alerting/t101.yaml`):

- **P-101 running current high**: the average running current over 15 minutes
  is above 21 A. P-101 starts at about 18 A, so this fires a little over three
  hours after the stack starts. Set `WEAR_PER_HOUR` to `12` to see it sooner:
  on our run it fired 15 and a half minutes after the plant started.
- **No history from T-101**: nothing reached QuestDB for 2 minutes. The SCADA
  screen keeps working when history stops, so nobody looking at it would
  notice. Stop FUXA (`docker compose stop fuxa`) to see it fire.

The rules show under Alerting in Grafana. Add a contact point (email, Slack,
a webhook) there to have them sent anywhere.

## Two other ways into QuestDB

FUXA's built-in history is the simplest route, but not the only one. Two more
run side by side, each writing a wide table with one row per second:

```bash
docker compose --profile alt-routes up -d --build
```

| Route                    | Table          | How                                                                 |
| ------------------------ | -------------- | ------------------------------------------------------------------- |
| FUXA (default)           | `scada_history`| FUXA's native QuestDB store, writes over HTTP                       |
| Node-RED                 | `t101_nodered` | Modbus read nodes, line protocol over HTTP (`nodered/flows.json`)   |
| Direct adapter           | `t101_adapter` | Python, QuestDB client over QWP with on-disk buffering (`adapter/`) |

The Node-RED editor is at http://localhost:1880.

### What happens when QuestDB goes away

To see which routes keep their data through an outage, stop QuestDB for 30
seconds and look for holes (`check_gaps.py` needs only Python 3):

```bash
docker compose stop questdb; sleep 30; docker compose start questdb
python3 check_gaps.py
```

On our run, QuestDB was unreachable for about 38 seconds in total, including
its restart:

| Route                                   | History lost |
| --------------------------------------- | ------------ |
| FUXA, native QuestDB store              | 37 to 38 s   |
| Node-RED, plain HTTP request (`BUFFER=off`) | 39 s     |
| Node-RED, buffered flow (default)       | none         |
| Direct adapter, QWP with `sf_dir`       | none         |

FUXA and the plain Node-RED flow both drop what they read while QuestDB is
away, and pick up again by themselves once it is back. The buffered Node-RED
flow keeps unsent rows in a file-backed context store and resends them with
the next write. The adapter gets the same from the QuestDB client: with
`sf_dir` in its connect string, unacknowledged rows wait on disk until QuestDB
takes them. `DEDUP UPSERT KEYS(ts)` on both tables turns resent rows into
no-ops.

## How the pieces are configured

### The PLC program

`plc/tank_control.st` is plain IEC 61131-3 Structured Text. OpenPLC v4 needs
the program compiled to C++ before it is uploaded, which the OpenPLC Editor
desktop app normally does. `plc-loader` does the same headlessly with the
STruC++ compiler, packs the upload the way the editor does, and installs it
through the runtime's REST API.

The compiled program lives inside the runtime container, not in its volume, so
`plc-loader` runs on every `docker compose up`. A restarted runtime keeps its
program; a recreated one gets it back from the loader.

Two plugin configurations ship with the program:

- `plc/modbus_master.json`: the PLC polls the plant as remote IO every 100 ms
  (discrete inputs to `%IX0.x`, input registers to `%IW0..3`, coils from
  `%QX0.x`).
- `plc/modbus_slave.json`: the PLC serves its own Modbus TCP on port 502 for
  the HMI.

To watch the program live in the OpenPLC Editor, connect it to
`https://localhost:8443` with user `admin`, password `edgebox-demo`.

### The history tables

`questdb-init` creates every table before anything writes to it
(`adapter/tables.py`). `scada_history` gets the columns FUXA expects, with
three changes FUXA's own `CREATE TABLE` does not make: `DOUBLE` values instead
of 32-bit `FLOAT`, `VARCHAR` instead of the legacy `STRING` type, and a TTL, so
old history is dropped before it can fill the disk.

### The SCADA project

The FUXA project is code: `fuxa/build_project.py` defines the device, tags and
alarms, and `fuxa/hmi.py` draws the screen. After changing either:

```bash
python3 fuxa/build_project.py
docker compose run --rm fuxa-loader
```

You can also edit the project in FUXA's own editor at http://localhost:1881,
but `fuxa-loader` overwrites it on the next `docker compose up`.

History storage is set in `fuxa/mysettings.json`: QuestDB as the store, writes
over HTTP on port 9000, reads over the PostgreSQL wire protocol on port 8812.
The trend on the SCADA screen reads its history back from QuestDB.

FUXA connects to its history store once, when the project loads, and does not
retry. If QuestDB is not answering at that moment, FUXA keeps running and
writes no history at all. That is why `fuxa` waits for the `questdb`
healthcheck in `compose.yaml`; on a real box, start QuestDB first too.

### Grafana

Everything is provisioned from `grafana/`: the QuestDB datasource, the
dashboard (generated by `grafana/build_dashboard.py`) and the alert rules.

## Versions

| Component                 | Version                              |
| ------------------------- | ------------------------------------ |
| OpenPLC Runtime           | v4.4.1                               |
| STruC++                   | 1.0.0                                |
| FUXA                      | 1.3.6 (build 3126, pinned by digest) |
| QuestDB                   | 10.3.0                               |
| QuestDB Python client     | 6.1.0                                |
| Grafana                   | 13.2.2                               |
| Grafana QuestDB plugin    | 0.1.8                                |
| Node-RED                  | 4.1.18                               |
| node-red-contrib-modbus   | 5.62.1                               |
| pymodbus                  | 3.8.6                                |
