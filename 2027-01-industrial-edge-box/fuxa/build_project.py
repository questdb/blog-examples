"""Generate the FUXA project (device, tags, alarms, HMI screen) as project.json.

The project is code so it can be reviewed and diffed; FUXA's own editor works
on the loaded project too, and can export it again.

    python fuxa/build_project.py      # writes fuxa/project.json
"""

import json
from pathlib import Path

from hmi import build_views, CHARTS

DEVICE = "plc"


def scaled(raw_high, scaled_high):
    return {"mode": "linear", "rawLow": 0, "rawHigh": raw_high,
            "scaledLow": 0, "scaledHigh": scaled_high}


def tag(tag_id, memaddress, address, tag_type, description, *, scale=None,
        history=True, interval=1):
    t = {
        "id": tag_id,
        "name": tag_id,
        "label": tag_id,
        "description": description,
        "type": tag_type,
        "memaddress": str(memaddress),
        "address": str(address),
        "divisor": 1,
    }
    if scale:
        t["scale"] = scale
    if history:
        # Store on every change, and at least once per interval (seconds).
        t["daq"] = {"enabled": True, "changed": True, "interval": interval, "restored": False}
    return t


# FUXA's Modbus areas. Coils must be the string "000000": FUXA keys its read
# blocks by that literal, and a plain 0 makes the coil tags fail to load.
DI, COIL, IR, HR = 100000, "000000", 300000, 400000

TAGS = [
    # Remote IO, as the PLC sees it (read-only for the HMI)
    tag("level", IR, 1, "Int16", "LT-101 tank level, %", scale=scaled(1000, 100)),
    tag("inflow", IR, 2, "Int16", "FT-101 inflow, m3/h", scale=scaled(1000, 100)),
    tag("outflow", IR, 3, "Int16", "FT-102 outflow, m3/h", scale=scaled(1000, 100)),
    tag("motor_current", IR, 4, "Int16", "P-101 motor current, A", scale=scaled(1000, 100)),
    tag("pump_running", DI, 1, "Bool", "P-101 run feedback"),
    tag("pump_tripped", DI, 2, "Bool", "P-101 overload relay tripped"),
    tag("level_hh", DI, 3, "Bool", "LSHH-101 high-high switch"),
    # PLC outputs and HMI commands (coils)
    tag("pump_cmd", COIL, 1, "Bool", "P-101 run command"),
    tag("hmi_reset", COIL, 9, "Bool", "HMI reset, momentary", history=False),
    tag("hmi_manual", COIL, 10, "Bool", "HMI manual mode"),
    tag("hmi_manual_run", COIL, 11, "Bool", "HMI manual run", history=False),
    # PLC status and setpoints (holding registers)
    tag("state", HR, 1, "Int16", "0 idle, 1 filling, 2 manual, 3 fault"),
    tag("alarm_word", HR, 2, "Int16", "bit 0 trip, 1 high-high, 2 low, 3 fail to start"),
    tag("pump_starts", HR, 3, "Int16", "P-101 starts since PLC start"),
    tag("sp_start", HR, 4, "Int16", "start filling at or below, %", scale=scaled(1000, 100)),
    tag("sp_stop", HR, 5, "Int16", "stop filling at or above, %", scale=scaled(1000, 100)),
]


def alarm(name, bit, text, kind="highhigh", ackmode="ackpassive"):
    """One alarm per bit of the PLC's alarm word."""
    sub = {"enabled": True, "checkdelay": 1, "timedelay": 0, "min": 1, "max": 1,
           "text": text, "group": "T-101", "ackmode": ackmode}
    a = {"name": name, "property": {"variableId": "alarm_word", "bitmask": 1 << bit}}
    a[kind] = sub
    return a


ALARMS = [
    alarm("P-101 overload", 0, "P-101 motor overload trip"),
    alarm("T-101 high-high", 1, "T-101 level high-high (LSHH-101)"),
    alarm("T-101 low", 2, "T-101 level low", kind="low", ackmode="float"),
    alarm("P-101 fail to start", 3, "P-101 commanded but no run feedback"),
]


def project():
    views, layout = build_views()
    return {
        "version": "1.01",
        "name": "T-101 edge box",
        "server": {"name": "FUXA Server", "id": "0", "type": "FuxaServer", "property": {}},
        "devices": {
            DEVICE: {
                "id": DEVICE,
                "name": DEVICE,
                "type": "ModbusTCP",
                "enabled": True,
                "polling": 500,
                "property": {"address": "openplc:502", "slaveid": "1"},
                "tags": {t["id"]: t for t in TAGS},
            }
        },
        "alarms": ALARMS,
        "charts": CHARTS,
        "hmi": {"views": views, "layout": layout},
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("project.json")
    out.write_text(json.dumps(project(), indent=1) + "\n")
    print(f"wrote {out}")
