#!/usr/bin/env python3
"""Subscribe to a robot's OPC UA Robotics nodes and write every change to QuestDB.

OPC UA Robotics (OPC 40010-1) puts a robot under a MotionDeviceSystem
object, with each component's live values in a ParameterSet: an axis's
ActualPosition and ActualSpeed, a motor's MotorTemperature, the safety
state's ProtectiveStop, and so on. This adapter finds every
MotionDeviceSystem under DeviceSet, walks its tree, subscribes to every
variable in every ParameterSet, and writes one row per data change into a
narrow table:

    robot_id   the MotionDeviceSystem, e.g. abb-tend-01
    component  the object that owns the ParameterSet, e.g. Axis3 or Motor3
    variable   the variable, e.g. ActualPosition
    value      the value, as a number (booleans as 0 or 1)
    text       the value as text, for strings and the enumerations

Each row is timestamped with the OPC UA source timestamp, the time the
controller says the value changed, and keeps the arrival time in
received_at.
"""

import argparse
import asyncio
import os
import time

import questdb
from asyncua import Client, ua
from questdb import TimestampNanos

DI_NS = "http://opcfoundation.org/UA/DI/"

# Enumerations from OPC 40010-1, stored as text next to the number
ENUMS = {
    "OperationalMode": {
        0: "OTHER",
        1: "MANUAL_REDUCED_SPEED",
        2: "MANUAL_HIGH_SPEED",
        3: "AUTOMATIC",
        4: "AUTOMATIC_EXTERNAL",
    },
    "ExecutionMode": {0: "CYCLE", 1: "CONTINUOUS", 2: "STEP"},
}


class Handler:
    """asyncua calls this for every data change the server reports."""

    def __init__(self, sender, tags):
        self.sender = sender
        self.tags = tags  # node id -> (robot_id, component, variable)

    def datachange_notification(self, node, val, data):
        robot_id, component, variable = self.tags[node.nodeid]
        dv = data.monitored_item.Value
        ts = dv.SourceTimestamp or dv.ServerTimestamp
        columns = {"received_at": TimestampNanos(time.time_ns())}
        if isinstance(val, bool):
            columns["value"] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)):
            columns["value"] = float(val)
            if variable in ENUMS:
                columns["text"] = ENUMS[variable].get(val, str(val))
        else:
            columns["text"] = str(val)
        self.sender.row(
            "robot_nodes",
            symbols={
                "robot_id": robot_id,
                "component": component,
                "variable": variable,
                "quality": dv.StatusCode.name if dv.StatusCode else "Good",
            },
            columns=columns,
            at=TimestampNanos(int(ts.timestamp() * 1_000_000_000)),
        )


async def find_parameters(node, di, robot_id, tags):
    """Walk a robot's tree; every variable in a ParameterSet becomes a tag."""
    for child in await node.get_children(nodeclassmask=ua.NodeClass.Object):
        name = await child.read_browse_name()
        if name.Name == "ParameterSet" and name.NamespaceIndex == di:
            component = (await node.read_browse_name()).Name
            for var in await child.get_children(nodeclassmask=ua.NodeClass.Variable):
                variable = (await var.read_browse_name()).Name
                tags[var.nodeid] = (robot_id, component, variable)
        else:
            await find_parameters(child, di, robot_id, tags)


async def discover(client):
    di = await client.get_namespace_index(DI_NS)
    device_set = await client.nodes.objects.get_child(f"{di}:DeviceSet")
    tags = {}
    for system in await device_set.get_children(nodeclassmask=ua.NodeClass.Object):
        # a MotionDeviceSystem has MotionDevices, Controllers and SafetyStates
        children = {(await c.read_browse_name()).Name for c in await system.get_children()}
        if {"MotionDevices", "Controllers", "SafetyStates"} <= children:
            robot_id = (await system.read_browse_name()).Name
            await find_parameters(system, di, robot_id, tags)
    return tags


async def run(args, sender):
    async with Client(args.endpoint) as client:
        tags = await discover(client)
        robots = sorted({t[0] for t in tags.values()})
        print(f"Subscribing to {len(tags)} variables of {robots}", flush=True)
        handler = Handler(sender, tags)
        # The server checks each variable every 100 ms and sends what changed.
        sub = await client.create_subscription(100, handler)
        await sub.subscribe_data_change([client.get_node(n) for n in tags])
        while True:
            await asyncio.sleep(args.flush_interval)
            # asyncua runs the handler on this same event loop, so the sender
            # is never used from two places at once.
            sender.flush()
            await client.check_connection()


async def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--endpoint", default=os.environ.get("OPCUA_ENDPOINT", "opc.tcp://localhost:4840/")
    )
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;lazy_connect=on;"),
    )
    parser.add_argument("--flush-interval", type=float, default=1.0)
    args = parser.parse_args()

    with questdb.connect(args.conf, auto_flush="off") as db, db.sender() as sender:
        while True:
            try:
                await run(args, sender)
            except (OSError, asyncio.TimeoutError, ua.UaError) as e:
                print(f"OPC UA connection lost ({e}), reconnecting", flush=True)
                await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(main())
