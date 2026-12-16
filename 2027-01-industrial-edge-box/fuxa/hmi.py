"""The T-101 process screen for FUXA, in a high-performance HMI style.

Grey background and muted equipment, with colour kept for what matters:
water, a running pump, and alarms. Static artwork is plain SVG; live parts
are FUXA widgets, each an SVG group with a `type` and an entry in `items`
that binds it to a tag.
"""

W, H = 1280, 776

BG = "#c9ccd0"
PANEL = "#dfe2e5"
EDGE = "#8a9097"
INK = "#1f2328"
MUTED = "#5b6168"
PIPE = "#6b7178"
WATER = "#4f86c6"
RUN = "#2f9e44"
OFF = "#eef0f2"
ALARM = "#d62828"
WARN = "#f2b705"

CHART_ID = "c_t101"
CHARTS = [{
    "id": CHART_ID,
    "name": "T-101",
    "lines": [
        {"id": "level", "name": "Level %", "device": "plc", "color": WATER, "yaxis": 1},
        {"id": "inflow", "name": "Inflow m³/h", "device": "plc", "color": RUN, "yaxis": 1},
        {"id": "outflow", "name": "Outflow m³/h", "device": "plc", "color": "#7048e8", "yaxis": 1},
        {"id": "motor_current", "name": "P-101 A", "device": "plc", "color": "#e8590c", "yaxis": 1},
    ],
}]

_svg = []
_items = {}
_n = 0


def _id(prefix):
    global _n
    _n += 1
    return f"{prefix}_t101{_n:03d}"


def static(markup):
    _svg.append(markup)


def text(x, y, s, size=14, fill=INK, anchor="start", weight="normal", family="sans-serif"):
    static(f'<text x="{x}" y="{y}" font-size="{size}" font-family="{family}" fill="{fill}" '
           f'font-weight="{weight}" text-anchor="{anchor}" stroke-width="0">{s}</text>')


def rect(x, y, w, h, fill, stroke="none", rx=0, sw=1):
    static(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="{sw}"/>')


def pipe(points, width=7):
    d = " ".join(f"{x},{y}" for x, y in points)
    static(f'<polyline points="{d}" fill="none" stroke="{PIPE}" stroke-width="{width}" '
           f'stroke-linejoin="round"/>')


def bubble(x, y, tag_a, tag_b):
    """ISA instrument bubble, field mounted."""
    static(f'<circle cx="{x}" cy="{y}" r="24" fill="{OFF}" stroke="{INK}" stroke-width="1.5"/>')
    text(x, y - 2, tag_a, 12, anchor="middle", weight="bold")
    text(x, y + 13, tag_b, 11, anchor="middle")


def _bind(tag, ranges=None, events=None, bitmask=None):
    prop = {"variableId": tag, "variable": tag, "variableSrc": "plc", "events": events or [],
            "alarmId": "", "alarmSrc": "", "alarm": "", "alarmColor": "", "actions": []}
    if ranges is not None:
        prop["ranges"] = ranges
    if bitmask is not None:
        prop["bitmask"] = bitmask
    return prop


def value(x, y, tag, unit="", size=18, fill=INK, anchor="start", weight="bold", decimals=1):
    gid = _id("VAL")
    static(f'<g type="svg-ext-value" id="{gid}" text-anchor="{anchor}" font-family="sans-serif" '
           f'font-size="{size}" fill="none" stroke-width="0">'
           f'<text id="{_id("VAL")}" x="{x}" y="{y}" font-size="{size}" font-family="sans-serif" '
           f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" stroke-width="0">##.#</text></g>')
    # FUXA reads the unit and decimals from ranges[0], with type 1 ("output").
    ranges = [{"type": 1, "text": unit.strip(), "fractionDigits": decimals}]
    _items[gid] = {"id": gid, "type": "svg-ext-value", "name": tag,
                   "property": _bind(tag, ranges), "label": "Value"}


LAMP_OFF = "#aeb4ba"
LAMP_OFF_DARK = "#5c636a"


def lamp(cx, cy, tag, on_color, r=9, bitmask=None, on_min=1, on_max=65535, off=LAMP_OFF):
    gid = _id("GSE")
    static(f'<g type="svg-ext-gauge_semaphore" id="{gid}" fill="{off}" stroke="{INK}" font-size="14">'
           f'<ellipse id="{_id("GSE")}" cx="{cx}" cy="{cy}" rx="{r}" ry="{r}" fill="{off}" '
           f'stroke="{INK}" stroke-width="1"/></g>')
    # Off everywhere outside [on_min, on_max], so a lamp never keeps a stale colour.
    ranges = [{"type": "range", "min": on_min, "max": on_max, "color": on_color}]
    if on_min > -32768:
        ranges.append({"type": "range", "min": -32768, "max": on_min - 1, "color": off})
    if on_max < 65535:
        ranges.append({"type": "range", "min": on_max + 1, "max": 65535, "color": off})
    _items[gid] = {"id": gid, "type": "svg-ext-gauge_semaphore", "name": tag,
                   "property": _bind(tag, ranges, bitmask=bitmask), "label": "HtmlSemaphore"}


def tank_level(x, y, w, h, tag):
    gid = _id("GXP")
    static(f'<g type="svg-ext-gauge_progress" id="{gid}" font-family="sans-serif" font-size="14">'
           f'<rect id="A-{gid}" x="{x}" y="{y}" width="{w}" height="{h}" fill="#e9ecef"/>'
           f'<rect id="B-{gid}" x="{x}" y="{y + h / 2}" width="{w}" height="{h / 2}" fill="{WATER}"/>'
           f'<foreignObject id="H-{gid}" x="{x}" y="{y}" width="{w}" height="{h}"/></g>')
    ranges = [{"type": "minmax", "min": 0, "max": 100, "style": [False, False], "color": WATER}]
    _items[gid] = {"id": gid, "type": "svg-ext-gauge_progress", "name": tag,
                   "property": _bind(tag, ranges), "label": "HtmlProgress"}


def pump(cx, cy, tag, r=30):
    """Pump symbol: the body is a semaphore (green while running), the
    triangle is static artwork on top. FUXA's semaphore colours its single
    child element, and current FUXA no longer animates the old motor widget."""
    gid = _id("GSE")
    static(f'<g type="svg-ext-gauge_semaphore" id="{gid}" fill="{OFF}" stroke="{INK}" font-size="14">'
           f'<ellipse id="{_id("GSE")}" cx="{cx}" cy="{cy}" rx="{r}" ry="{r}" fill="{OFF}" '
           f'stroke="{INK}" stroke-width="2"/></g>')
    static(f'<path d="M{cx - r * 0.45},{cy - r * 0.62} L{cx + r * 0.75},{cy} '
           f'L{cx - r * 0.45},{cy + r * 0.62} Z" fill="{INK}" stroke="none" pointer-events="none"/>')
    ranges = [
        {"type": "range", "min": 1, "max": 1, "color": RUN},
        {"type": "range", "min": 0, "max": 0, "color": OFF},
    ]
    _items[gid] = {"id": gid, "type": "svg-ext-gauge_semaphore", "name": tag,
                   "property": _bind(tag, ranges), "label": "HtmlSemaphore"}


def button(x, y, w, h, label, tag, set_value, color="#495057"):
    gid = _id("HXB")
    static(f'<g type="svg-ext-html_button" id="{gid}" fill="#FFFFFF" font-size="14" '
           f'font-family="sans-serif" text-anchor="right" stroke="#000000">'
           f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" stroke-width="0"/>'
           f'<foreignObject id="H-{gid}" x="{x}" y="{y}" width="{w}" height="{h}">'
           f'<button id="B-{gid}" style="width: 100%; height: 100%; background-color: {color}; '
           f'color: #ffffff; font-weight: bold; letter-spacing: 0.04em; border: none;">{label}</button>'
           f'</foreignObject></g>')
    events = [{"type": "click", "action": "onSetValue", "actparam": str(set_value)}]
    _items[gid] = {"id": gid, "type": "svg-ext-html_button", "name": label,
                   "property": _bind(tag, events=events), "label": "HtmlButton"}


def setpoint(x, y, w, h, tag):
    gid = _id("HXI")
    static(f'<g type="svg-ext-html_input" id="{gid}" fill="#ffffff" stroke="#000000" font-size="16" '
           f'font-family="sans-serif" text-anchor="right">'
           f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffff" stroke="{EDGE}"/>'
           f'<foreignObject id="H-{gid}" x="{x}" y="{y}" width="{w}" height="{h}">'
           f'<input id="I-{gid}" type="text" style="width: calc(100% - 8px); height: calc(100% - 6px); '
           f'text-align: right; border: unset; font-size: 16px; font-weight: bold;"/>'
           f'</foreignObject></g>')
    prop = _bind(tag, [{"type": 1, "text": "", "fractionDigits": 1}])
    # Show the PLC's value, except while the operator is typing in the field.
    prop["options"] = {"updated": True}
    _items[gid] = {"id": gid, "type": "svg-ext-html_input", "name": tag,
                   "property": prop, "label": "HtmlInput"}


CHART_SPARE = 54   # FUXA draws the chart this much shorter than its box


def trend(x, y, w, h):
    gid = _id("HXC")
    static(f'<g type="svg-ext-html_chart" id="{gid}" fill="#FFFFFF" font-size="14" '
           f'font-family="sans-serif" stroke="#000000">'
           f'<rect x="{x}" y="{y}" width="{w}" height="{h - CHART_SPARE}" fill="#ffffff" stroke-width="0"/>'
           f'<foreignObject id="H-{gid}" x="{x}" y="{y}" width="{w}" height="{h}">'
           f'<div id="D-{gid}" style="width: 100%; height: 100%;"></div></foreignObject></g>')
    # A live chart over the last 30 minutes, backfilled from the history
    # store (QuestDB) when the screen opens.
    options = {
        "title": "", "titleHeight": 0, "fontFamily": "sans-serif",
        "legendFontSize": 13, "axisLabelFontSize": 12,
        "colorBackground": "rgba(255,255,255,0)", "legendBackground": "rgba(255,255,255,0)",
        "axisLineColor": "rgba(91,97,104,1)", "axisLabelColor": "rgba(31,35,40,1)",
        "legendMode": "follow",
        "labelsDivWidth": 0, "decimalsPrecision": 1, "realtime": 30,
        "loadOldValues": True, "mouseWheelScroll": False, "mouseWheelZoom": False,
        "staticChart": False, "dateFormat": "YYYY_MM_DD", "timeFormat": "hh_mm_ss",
        "width": w, "height": h, "series": [],
    }
    _items[gid] = {"id": gid, "type": "svg-ext-html_chart", "name": "T-101 trend",
                   "property": {"id": CHART_ID, "type": "realtime1", "options": options},
                   "label": "HtmlChart"}


def draw():
    rect(0, 0, W, H, BG)

    # Header
    rect(0, 0, W, 52, "#3b4046")
    text(24, 33, "T-101", 22, "#ffffff", weight="bold")
    text(100, 33, "Process water buffer tank", 18, "#d0d4d8")
    states = [("IDLE", 0, "#f8f9fa"), ("FILLING", 1, "#40c057"), ("MANUAL", 2, WARN), ("FAULT", 3, ALARM)]
    for i, (label, n, color) in enumerate(states):
        x = 820 + i * 112
        lamp(x, 26, "state", color, r=8, on_min=n, on_max=n, off=LAMP_OFF_DARK)
        text(x + 14, 31, label, 13, "#ffffff", weight="bold")

    # Process mimic panel
    rect(20, 68, 840, 452, PANEL, EDGE, rx=4)
    text(36, 92, "PROCESS", 12, MUTED, weight="bold")

    # Supply into P-101, discharge up and over into the tank top
    pipe([(40, 420), (210, 420)])
    text(44, 408, "From well", 12, MUTED)
    pipe([(270, 420), (350, 420), (350, 150), (540, 150), (540, 172)])

    # Pump P-101
    pump(240, 420, "pump_running")
    text(240, 474, "P-101", 15, INK, "middle", "bold")
    value(240, 496, "motor_current", " A", 15, INK, "middle")

    # FT-101 on the discharge line
    bubble(350, 285, "FT", "101")
    static(f'<line x1="308" y1="285" x2="326" y2="285" stroke="{INK}" stroke-width="1"/>')
    value(302, 291, "inflow", " m³/h", 16, anchor="end")

    # Tank T-101 with a live level
    rect(450, 172, 180, 300, "#ffffff", INK, rx=10, sw=2.5)
    tank_level(456, 178, 168, 288, "level")
    text(540, 494, "T-101", 15, INK, "middle", "bold")
    text(540, 512, "2 m³", 12, MUTED, "middle")

    # LSHH-101 switch and LT-101 transmitter, on the right of the tank
    bubble(680, 200, "LSHH", "101")
    static(f'<line x1="630" y1="200" x2="656" y2="200" stroke="{INK}" stroke-width="1" stroke-dasharray="4 3"/>')
    lamp(716, 182, "level_hh", ALARM, r=7)
    bubble(680, 300, "LT", "101")
    static(f'<line x1="630" y1="300" x2="656" y2="300" stroke="{INK}" stroke-width="1" stroke-dasharray="4 3"/>')
    value(712, 310, "level", " %", 28)

    # Outlet to the process, through FT-102
    pipe([(630, 450), (840, 450)])
    bubble(740, 400, "FT", "102")
    static(f'<line x1="740" y1="424" x2="740" y2="446" stroke="{INK}" stroke-width="1"/>')
    value(770, 406, "outflow", " m³/h", 16)
    static(f'<path d="M834,440 L852,450 L834,460 Z" fill="{PIPE}"/>')
    text(780, 480, "To process", 12, MUTED)

    # Control panel
    rect(876, 68, 384, 452, PANEL, EDGE, rx=4)
    text(892, 92, "P-101 CONTROL", 12, MUTED, weight="bold")

    text(892, 126, "Mode", 14, INK, weight="bold")
    button(892, 136, 110, 36, "AUTO", "hmi_manual", 0, "#495057")
    button(1012, 136, 110, 36, "MANUAL", "hmi_manual", 1, "#495057")

    text(892, 202, "Manual command", 14, INK, weight="bold")
    button(892, 212, 110, 36, "START", "hmi_manual_run", 1, RUN)
    button(1012, 212, 110, 36, "STOP", "hmi_manual_run", 0, "#868e96")

    text(892, 280, "Setpoints", 14, INK, weight="bold")
    text(892, 310, "Start filling at", 14, INK)
    setpoint(1052, 292, 80, 28, "sp_start")
    text(1140, 311, "%", 14, INK)
    text(892, 346, "Stop filling at", 14, INK)
    setpoint(1052, 328, 80, 28, "sp_stop")
    text(1140, 347, "%", 14, INK)

    text(892, 388, "Alarms", 14, INK, weight="bold")
    alarms = [("P-101 overload trip", 1, ALARM), ("T-101 level high-high", 2, ALARM),
              ("T-101 level low", 4, WARN), ("P-101 failed to start", 8, ALARM)]
    for i, (label, mask, color) in enumerate(alarms):
        y = 410 + i * 24
        lamp(902, y, "alarm_word", color, r=7, bitmask=mask)
        text(918, y + 5, label, 13, INK)
    button(1132, 402, 112, 36, "RESET", "hmi_reset", 1, ALARM)
    text(1132, 456, "Starts", 13, MUTED)
    value(1244, 456, "pump_starts", "", 15, INK, "end", decimals=0)

    # Trend from the historian
    rect(20, 536, 1240, 278 - CHART_SPARE, PANEL, EDGE, rx=4)
    text(36, 558, "TREND, LAST 30 MINUTES  (history from QuestDB)", 12, MUTED, weight="bold")
    x = 760
    for line in CHARTS[0]["lines"]:
        static(f'<rect x="{x}" y="548" width="14" height="4" fill="{line["color"]}"/>')
        text(x + 20, 556, line["name"], 12, INK)
        x += 120
    trend(30, 566, 1220, 240)


def build_views():
    _svg.clear()
    _items.clear()
    draw()
    svg = (f'<svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" '
           f'xmlns:svg="http://www.w3.org/2000/svg" xmlns:html="http://www.w3.org/1999/xhtml">'
           f'<g><title>Layer 1</title>{"".join(_svg)}</g></svg>')
    view = {
        "id": "v_t101",
        "name": "T-101",
        "profile": {"width": W, "height": H, "bkcolor": BG},
        "items": dict(_items),
        "variables": {},
        "svgcontent": svg,
    }
    layout = {"start": "v_t101", "navigation": {"mode": "void"}, "header": {}}
    return [view], layout
