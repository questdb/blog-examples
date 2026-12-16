"""Read T-101 from the PLC over Modbus and write it straight to QuestDB.

The direct route, without Node-RED or the SCADA in between: one wide row per
poll into t101_adapter, sent over QWP.

The QuestDB client keeps every row until QuestDB acknowledges it. With
`sf_dir` in the connect string that backlog lives on disk, so an outage of
QuestDB, or a restart of this adapter, loses nothing: the rows are sent when
the connection comes back, and DEDUP on the table drops any that were sent
twice.
"""

import logging
import os
import time

import questdb
from pymodbus.client import ModbusTcpClient
from questdb import TimestampNanos

PLC_HOST = os.environ.get("PLC_HOST", "openplc")
CONF = os.environ.get(
    "QDB_CLIENT_CONF", "ws::addr=questdb:9000;lazy_connect=on;sf_dir=/var/lib/adapter;"
)
POLL_S = float(os.environ.get("POLL_S", "1.0"))

log = logging.getLogger("adapter")


def read_plc(plc: ModbusTcpClient) -> dict:
    """One consistent snapshot of the PLC's tags, in engineering units."""
    di = plc.read_discrete_inputs(0, count=3)
    ir = plc.read_input_registers(0, count=4)
    hr = plc.read_holding_registers(0, count=3)
    for r in (di, ir, hr):
        if r.isError():
            raise IOError(f"Modbus read failed: {r}")
    level, inflow, outflow, current = (v / 10.0 for v in ir.registers)
    running, tripped, hh = di.bits[:3]
    state, alarms, starts = hr.registers
    return {
        "level": level, "inflow": inflow, "outflow": outflow, "motor_current": current,
        "pump_running": bool(running), "pump_tripped": bool(tripped), "level_hh": bool(hh),
        "state": state, "alarm_word": alarms, "pump_starts": starts,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    plc = ModbusTcpClient(PLC_HOST, port=502, timeout=2)
    rows = 0
    # The client's own flushing is off; we flush once per poll.
    with questdb.connect(CONF, auto_flush="off") as db, db.sender() as sender:
        log.info("polling %s every %.1fs", PLC_HOST, POLL_S)
        next_poll = time.monotonic()
        while True:
            next_poll += POLL_S
            try:
                if not plc.connected:
                    plc.connect()
                snapshot = read_plc(plc)
            except Exception as e:  # PLC unreachable: skip this poll, try again
                log.warning("PLC read failed: %s", e)
                plc.close()
            else:
                ints = {k: snapshot.pop(k) for k in ("state", "alarm_word", "pump_starts")}
                sender.row("t101_adapter", columns={**snapshot, **ints}, at=TimestampNanos.now())
                try:
                    sender.flush()
                except Exception as e:
                    log.warning("flush failed: %s", e)
                rows += 1
                if rows % 60 == 0:
                    log.info("%d rows written", rows)
            time.sleep(max(0.0, next_poll - time.monotonic()))


if __name__ == "__main__":
    main()
