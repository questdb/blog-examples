#!/usr/bin/env python3
"""Subscribe to MQTT and write each JSON message to QuestDB.

The simplest way to collect MQTT into QuestDB: one process with an MQTT
client and a QuestDB client. It's an alternative to the Iggy pipeline in this
example, and writes the same table.

Three settings keep it from losing messages:

- QoS 1 and a persistent session (clean_start off, with a session expiry),
  so the broker keeps messages for this client while it's down.
- Manual acknowledgement: paho normally acknowledges a message to the broker
  as soon as it arrives. Here we acknowledge only after QuestDB has confirmed
  the flush that carried it, so a crash in between makes the broker send it
  again rather than lose it.
- DEDUP keys on the table, so a message the broker sends twice is stored
  once.

What it doesn't give you: a log to replay, and more than one process per
subscription without MQTT 5 shared subscriptions ($share/group/topic). That's
what the Iggy pipeline adds.
"""

import argparse
import json
import os
import time

import paho.mqtt.client as mqtt
import questdb
from paho.mqtt.properties import Properties
from paho.mqtt.packettypes import PacketTypes
import numpy as np
from questdb import TimestampNanos

SYMBOLS = ("robot_id", "controller_state", "op_mode", "program_state")


def column(value):
    """JSON numbers become DOUBLE, lists of numbers become DOUBLE[]."""
    if isinstance(value, list):
        return np.array(value, dtype=np.float64)
    return float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MQTT_PORT", "1883")))
    parser.add_argument("--topic", default="cell/+/state")
    parser.add_argument("--table", default="palletizer")
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;lazy_connect=on;"),
    )
    parser.add_argument("--flush-interval", type=float, default=1.0)
    args = parser.parse_args()

    pending = []  # (mid, qos) of messages written but not yet acknowledged

    with questdb.connect(args.conf, auto_flush="off") as db, db.sender() as sender:

        def on_connect(client, userdata, flags, reason_code, properties):
            print(f"Connected to {args.broker}: {reason_code}", flush=True)
            client.subscribe(args.topic, qos=1)

        def on_message(client, userdata, msg):
            data = json.loads(msg.payload)
            ts = data.pop("ts")
            symbols = {k: data.pop(k) for k in SYMBOLS if k in data}
            sender.row(
                args.table,
                symbols=symbols,
                columns={k: column(v) for k, v in data.items()},
                at=TimestampNanos(ts),
            )
            pending.append((msg.mid, msg.qos))

        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="questdb-mqtt-ingest",
            protocol=mqtt.MQTTv5,
            manual_ack=True,
        )
        client.on_connect = on_connect
        client.on_message = on_message
        connect_props = Properties(PacketTypes.CONNECT)
        connect_props.SessionExpiryInterval = 3600
        # MQTT 5 Receive Maximum: how many QoS 1 messages the broker may send
        # before we acknowledge any. We acknowledge once per flush, so this
        # must hold more than a flush interval's worth of messages. Without
        # it, Mosquitto sent us 20 at a time, about 20 messages a second,
        # and a backlog after a restart took a minute to clear.
        connect_props.ReceiveMaximum = 10000
        while True:
            try:
                client.connect(args.broker, args.port, clean_start=False, properties=connect_props)
                break
            except OSError as e:
                print(f"Waiting for the broker: {e}", flush=True)
                time.sleep(1)

        # One thread does everything: the MQTT network loop, the QuestDB
        # writes and the flushes, so the sender is never used concurrently.
        last_flush = time.monotonic()
        written = 0
        while True:
            client.loop(timeout=0.1)
            if time.monotonic() - last_flush >= args.flush_interval:
                if pending:
                    sender.flush()  # returns once QuestDB has acknowledged the rows
                    for mid, qos in pending:
                        client.ack(mid, qos)
                    written += len(pending)
                    pending.clear()
                last_flush = time.monotonic()
                if written and written % 1000 < 11:
                    print(f"{written} messages written", flush=True)


if __name__ == "__main__":
    main()
