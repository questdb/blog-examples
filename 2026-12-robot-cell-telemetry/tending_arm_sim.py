#!/usr/bin/env python3
"""Simulated robot arm with an OPC UA server, laid out like OPC UA Robotics.

OPC UA Robotics (OPC 40010-1) is the OPC UA companion specification for
robots. It defines how a robot system appears in an OPC UA address space:
motion devices with their axes and power trains, controllers with their
task controls, and safety states. Robot controllers that support it, such
as ABB's OmniCore with its Embedded OPC UA Server, expose their data in that
shape.

This simulator serves a six-axis machine-tending arm, abb-tend-01, with the
browse names and layout of OPC 40010-1, simplified: plain objects and
variables, without the specification's type definitions.

    DeviceSet/
      abb-tend-01/                      MotionDeviceSystem
        MotionDevices/
          abb-tend-01-arm/              MotionDevice
            ParameterSet/               SpeedOverride, OnPath, InControl
            Axes/
              Axis1 .. Axis6/
                ParameterSet/           ActualPosition, ActualSpeed
            PowerTrains/
              PowerTrain1 .. PowerTrain6/
                Motor1 .. Motor6/
                  ParameterSet/         MotorTemperature, BrakeReleased,
                                        EffectiveLoadRate
        Controllers/
          Controller/
            TaskControls/
              TaskControl/
                ParameterSet/           TaskProgramName, TaskProgramLoaded,
                                        ExecutionMode
        SafetyStates/
          SafetyState/
            ParameterSet/               OperationalMode, EmergencyStop,
                                        ProtectiveStop

The arm loads a part into a machine tool, waits while it's machined, and
unloads it, in a cycle of about 14 seconds. Every five minutes the operator
opens the machine's door, which puts the arm in a protective stop for ten
seconds. And the motor on axis 3 is wearing: it runs hotter than its
neighbours from the start, and its temperature keeps climbing, by about
12 degrees an hour, which is what the queries look for.
"""

import asyncio
import math
import os
import random
import time
from datetime import datetime, timezone

from asyncua import Server, ua

ROBOTICS_NS = "http://opcfoundation.org/UA/Robotics/"
DI_NS = "http://opcfoundation.org/UA/DI/"
SYSTEM = "abb-tend-01"
CYCLE_S = 14.0
PROTECTIVE_STOP_EVERY_S = 300
PROTECTIVE_STOP_FOR_S = 10
AUTOMATIC = 3  # OperationalModeEnumeration
CONTINUOUS = 1  # ExecutionModeEnumeration

# joint path per cycle: amplitude and offset in degrees
PATH = [(70, 0), (25, -20), (30, 40), (60, 0), (35, 30), (90, 0)]
# axis 3's motor is the worn one
LOAD_RATE = [28, 46, 52, 18, 14, 9]


class Arm:
    def __init__(self):
        self.started = time.monotonic()

    async def build(self, server):
        rob = await server.register_namespace(ROBOTICS_NS)
        di = await server.register_namespace(DI_NS)
        D, B, S, I, U = (
            ua.VariantType.Double,
            ua.VariantType.Boolean,
            ua.VariantType.String,
            ua.VariantType.Int32,
            ua.VariantType.UInt16,
        )
        device_set = await server.nodes.objects.add_object(di, "DeviceSet")
        system = await device_set.add_object(rob, SYSTEM)

        devices = await system.add_folder(rob, "MotionDevices")
        device = await devices.add_object(rob, f"{SYSTEM}-arm")
        params = await device.add_object(di, "ParameterSet")
        self.speed_override = await params.add_variable(rob, "SpeedOverride", ua.Variant(100.0, D))
        self.on_path = await params.add_variable(rob, "OnPath", ua.Variant(True, B))
        self.in_control = await params.add_variable(rob, "InControl", ua.Variant(True, B))

        axes = await device.add_folder(rob, "Axes")
        trains = await device.add_folder(rob, "PowerTrains")
        self.axes, self.motors = [], []
        for i in range(1, 7):
            axis = await axes.add_object(rob, f"Axis{i}")
            p = await axis.add_object(di, "ParameterSet")
            self.axes.append(
                (
                    await p.add_variable(rob, "ActualPosition", ua.Variant(0.0, D)),
                    await p.add_variable(rob, "ActualSpeed", ua.Variant(0.0, D)),
                )
            )
            train = await trains.add_object(rob, f"PowerTrain{i}")
            motor = await train.add_object(rob, f"Motor{i}")
            p = await motor.add_object(di, "ParameterSet")
            self.motors.append(
                (
                    await p.add_variable(rob, "MotorTemperature", ua.Variant(35.0, D)),
                    await p.add_variable(rob, "BrakeReleased", ua.Variant(True, B)),
                    await p.add_variable(rob, "EffectiveLoadRate", ua.Variant(0, U)),
                )
            )

        controllers = await system.add_folder(rob, "Controllers")
        controller = await controllers.add_object(rob, "Controller")
        tasks = await controller.add_folder(rob, "TaskControls")
        task = await tasks.add_object(rob, "TaskControl")
        p = await task.add_object(di, "ParameterSet")
        await p.add_variable(rob, "TaskProgramName", ua.Variant("T_ROB1/MachineTending", S))
        await p.add_variable(rob, "TaskProgramLoaded", ua.Variant(True, B))
        self.execution_mode = await p.add_variable(
            rob, "ExecutionMode", ua.Variant(CONTINUOUS, I)
        )

        safety = await system.add_folder(rob, "SafetyStates")
        state = await safety.add_object(rob, "SafetyState")
        p = await state.add_object(di, "ParameterSet")
        await p.add_variable(rob, "OperationalMode", ua.Variant(AUTOMATIC, I))
        await p.add_variable(rob, "EmergencyStop", ua.Variant(False, B))
        self.protective_stop = await p.add_variable(rob, "ProtectiveStop", ua.Variant(False, B))

    @staticmethod
    async def write(node, value, vtype):
        now = datetime.now(timezone.utc)
        await node.write_value(
            ua.DataValue(ua.Variant(value, vtype), SourceTimestamp=now, ServerTimestamp=now)
        )

    async def run(self):
        D, B, U = ua.VariantType.Double, ua.VariantType.Boolean, ua.VariantType.UInt16
        temps = [35.0] * 6
        phase = 0.0
        stopped = False
        tick = 0
        while True:
            now_s = time.time()
            stop = (now_s % PROTECTIVE_STOP_EVERY_S) >= PROTECTIVE_STOP_EVERY_S - PROTECTIVE_STOP_FOR_S
            if stop != stopped:
                stopped = stop
                await self.write(self.protective_stop, stop, B)
                await self.write(self.on_path, not stop, B)
                await self.write(self.speed_override, 0.0 if stop else 100.0, D)
            if not stop:
                phase = (phase + 0.1) % CYCLE_S
            u = 2 * math.pi * phase / CYCLE_S
            for i, (amp, off) in enumerate(PATH):
                pos_node, speed_node = self.axes[i]
                pos = off + amp * math.sin(u + i * 0.4)
                speed = 0.0 if stop else amp * (2 * math.pi / CYCLE_S) * math.cos(u + i * 0.4)
                await self.write(pos_node, round(pos + random.gauss(0, 0.005), 4), D)
                await self.write(speed_node, round(speed, 4), D)
            if tick % 10 == 0:  # temperatures and load once a second
                hours = (time.monotonic() - self.started) / 3600
                for i, (temp_node, _brake, load_node) in enumerate(self.motors):
                    load = 0 if stop else LOAD_RATE[i] + random.randint(-2, 2)
                    target = 32.0 + 0.25 * LOAD_RATE[i]
                    if i == 2:
                        # the worn motor runs hotter, and more so over time
                        target += 6.0 + 12.0 * hours
                    temps[i] += (target - temps[i]) * 0.01
                    await self.write(temp_node, round(temps[i] + random.gauss(0, 0.03), 2), D)
                    await self.write(load_node, load, U)
            tick += 1
            await asyncio.sleep(0.1)


async def main():
    server = Server()
    await server.init()
    endpoint = os.environ.get("OPCUA_ENDPOINT", "opc.tcp://0.0.0.0:4840/")
    server.set_endpoint(endpoint)
    server.set_server_name("Simulated robot controller (OPC UA Robotics layout)")
    arm = Arm()
    await arm.build(server)
    async with server:
        print(f"OPC UA server listening on {endpoint}", flush=True)
        await arm.run()


if __name__ == "__main__":
    asyncio.run(main())
