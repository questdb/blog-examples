"""Plant simulator for tank T-101, served as Modbus TCP remote IO.

The PLC polls this the way it would poll a remote IO rack:

  discrete inputs  0 pump running feedback
                   1 pump overload tripped
                   2 LSHH-101 high-high level switch
  input registers  0 LT-101 level, 0.1 %
                   1 FT-101 inflow, 0.1 m3/h
                   2 FT-102 outflow, 0.1 m3/h
                   3 P-101 motor current, 0.1 A
  coils            0 pump run command (written by the PLC)
                   1 overload reset (written by the PLC)
  holding register 0 write 1 to trip the pump now (`python plant.py trip`)

Physics are simple on purpose: a 2 m3 tank, a pump whose flow drops and
current rises as its bearings wear, a consumer whose demand swings over a
15 minute cycle, and overload trips at random.
"""

import asyncio
import logging
import math
import os
import random
import time

from pymodbus.datastore import (
    ModbusSequentialDataBlock,
    ModbusServerContext,
    ModbusSlaveContext,
)
from pymodbus.server import StartAsyncTcpServer

TANK_M3 = 2.0                  # tank volume at 100 %
PUMP_FLOW_M3H = 30.0           # pump flow when new
PUMP_CURRENT_A = 18.0          # motor current when new
DEMAND_MEAN_M3H = 14.0
DEMAND_SWING_M3H = 8.0
DEMAND_PERIOD_S = 900.0
TICK_S = 0.1

# Bearing wear grows over time: flow falls, current climbs.
WEAR_PER_HOUR = float(os.environ.get("WEAR_PER_HOUR", "0.25"))
# Mean seconds of running between overload trips.
TRIP_MEAN_S = float(os.environ.get("TRIP_MEAN_S", "1200"))

FC_COILS, FC_DI, FC_HR, FC_IR = 1, 2, 3, 4

log = logging.getLogger("plant")


class Tank:
    def __init__(self):
        self.level = 50.0        # %
        self.wear = 0.0          # 0 = new
        self.tripped = False
        self.running = False
        self.run_since = 0.0
        self.last_reset = False
        self.inflow = 0.0
        self.outflow = 0.0
        self.current = 0.0
        self.t0 = time.monotonic()

    def step(self, run_cmd: bool, reset: bool, force_trip: bool, now: float) -> None:
        if reset and not self.last_reset and self.tripped:
            self.tripped = False
            log.info("overload relay reset")
        self.last_reset = reset

        was_running = self.running
        self.running = run_cmd and not self.tripped
        if self.running and not was_running:
            self.run_since = now

        if self.running and (force_trip or random.random() < TICK_S / TRIP_MEAN_S):
            self.tripped = True
            self.running = False
            log.info("pump P-101 tripped on overload")

        self.wear += WEAR_PER_HOUR * TICK_S / 3600.0

        if self.running:
            self.inflow = PUMP_FLOW_M3H * max(0.0, 1.0 - 0.1 * self.wear)
            inrush = 2.5 if now - self.run_since < 1.5 else 1.0
            self.current = (PUMP_CURRENT_A + 4.0 * self.wear) * inrush
            self.current += random.gauss(0.0, 0.25)
        else:
            self.inflow = 0.0
            self.current = 0.0

        t = now - self.t0
        demand = DEMAND_MEAN_M3H + DEMAND_SWING_M3H * math.sin(2 * math.pi * t / DEMAND_PERIOD_S)
        demand = max(0.0, demand + random.gauss(0.0, 0.4))
        self.outflow = demand if self.level > 0.5 else 0.0

        net_m3 = (self.inflow - self.outflow) * TICK_S / 3600.0
        self.level = min(100.0, max(0.0, self.level + 100.0 * net_m3 / TANK_M3))


async def simulate(context: ModbusServerContext) -> None:
    tank = Tank()
    slave = context[0]
    while True:
        now = time.monotonic()
        run_cmd, reset = slave.getValues(FC_COILS, 0, 2)
        force_trip = slave.getValues(FC_HR, 0, 1)[0] == 1
        if force_trip:
            slave.setValues(FC_HR, 0, [0])
        tank.step(bool(run_cmd), bool(reset), force_trip, now)

        slave.setValues(FC_DI, 0, [tank.running, tank.tripped, tank.level >= 95.0])
        slave.setValues(FC_IR, 0, [
            round(tank.level * 10),
            round(tank.inflow * 10),
            round(tank.outflow * 10),
            max(0, round(tank.current * 10)),
        ])
        await asyncio.sleep(TICK_S)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    slave = ModbusSlaveContext(
        di=ModbusSequentialDataBlock(0, [0] * 8),
        co=ModbusSequentialDataBlock(0, [0] * 8),
        hr=ModbusSequentialDataBlock(0, [0] * 8),
        ir=ModbusSequentialDataBlock(0, [0] * 8),
    )
    context = ModbusServerContext(slaves=slave, single=True)
    asyncio.create_task(simulate(context))
    log.info("remote IO for T-101 listening on 5020")
    await StartAsyncTcpServer(context=context, address=("0.0.0.0", 5020))


def trip() -> None:
    """Trip P-101 on overload now (it trips only while running)."""
    from pymodbus.client import ModbusTcpClient

    client = ModbusTcpClient("127.0.0.1", port=5020)
    client.connect()
    client.write_register(0, 1)
    client.close()
    print("P-101 trip requested")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["trip"]:
        trip()
    else:
        asyncio.run(main())
