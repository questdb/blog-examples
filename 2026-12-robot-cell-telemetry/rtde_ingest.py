#!/usr/bin/env python3
"""Read a Universal Robots arm over RTDE and write every sample to QuestDB.

RTDE (Real-Time Data Exchange) is UR's own protocol: a TCP connection on port
30004 where the client lists the fields it wants and the controller streams
them at up to 500 Hz. This adapter asks for joint positions, velocities,
currents and temperatures, the tool pose and force, and the robot and safety
modes, and writes one row per sample. Joint values arrive as six numbers, one
per joint, and are written as DOUBLE[] arrays.

RTDE's `timestamp` is seconds since the controller started, not wall-clock
time. The adapter places each sample by the controller's clock, so sample
spacing comes from the robot and not from when packets happened to arrive,
and maps that clock onto the wall clock, so arm rows line up with the rest
of the cell. See ControllerClock.
"""

import argparse
import os
import time

import numpy as np
import questdb
import rtde.rtde as rtde
from questdb import TimestampNanos

FIELDS = [
    "timestamp",
    "robot_mode",
    "safety_mode",
    "runtime_state",
    "speed_scaling",
    "actual_q",
    "actual_qd",
    "actual_current",
    "joint_temperatures",
    "actual_TCP_pose",
    "actual_TCP_force",
]

# robot_mode and safety_mode values, from UR's RTDE guide
ROBOT_MODE = {
    -1: "no_controller", 0: "disconnected", 1: "confirm_safety", 2: "booting",
    3: "power_off", 4: "power_on", 5: "idle", 6: "backdrive", 7: "running",
    8: "updating_firmware",
}
SAFETY_MODE = {
    1: "normal", 2: "reduced", 3: "protective_stop", 4: "recovery",
    5: "safeguard_stop", 6: "system_emergency_stop", 7: "robot_emergency_stop",
    8: "violation", 9: "fault", 10: "validate_joint_id", 11: "undefined",
    12: "automatic_mode_safeguard_stop", 13: "system_three_position_enabling_stop",
}
RUNTIME_PLAYING = 2


class ControllerClock:
    """Maps the controller's clock, in seconds since it started, to wall-clock
    nanoseconds.

    It anchors at the first sample, then every 10 seconds of controller time
    it measures how fast the controller's clock runs against the wall clock
    and follows that rate from there. On a real controller the rate stays
    within a few parts per million of 1. URSim under emulation, on a machine
    with another CPU architecture, can run noticeably slower than real time,
    and without this its samples would drift further behind the rest of the
    cell every minute. Mapped times stay continuous and increasing.
    """

    REFIT_EVERY_S = 10.0

    def __init__(self):
        self.anchor = None  # controller s, mapped ns and wall ns at the last refit
        self.rate = 1.0  # wall seconds per controller second

    def to_wall_ns(self, controller_s):
        now = time.time_ns()
        if self.anchor is None:
            self.anchor = (controller_s, now, now)
            return now
        c0, m0, w0 = self.anchor
        elapsed = controller_s - c0
        mapped = m0 + elapsed * self.rate * 1e9
        if elapsed >= self.REFIT_EVERY_S:
            # The controller's measured rate, plus enough to close the gap
            # between mapped time and the wall clock over the next window.
            measured = (now - w0) / 1e9 / elapsed
            self.rate = max(measured + (now - mapped) / 1e9 / elapsed, 0.01)
            self.anchor = (controller_s, mapped, now)
        return int(mapped)


def connect(host, port, frequency):
    while True:
        try:
            con = rtde.RTDE(host, port)
            con.connect()
            break
        except Exception as e:  # the controller may still be booting
            print(f"Waiting for RTDE on {host}:{port}: {e}", flush=True)
            time.sleep(2)
    version = con.get_controller_version()
    print(f"Connected to controller {version}", flush=True)
    if not con.send_output_setup(FIELDS, frequency=frequency):
        raise SystemExit("The controller refused the RTDE output setup")
    if not con.send_start():
        raise SystemExit("The controller refused to start RTDE synchronization")
    return con


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=os.environ.get("ROBOT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=30004)
    parser.add_argument("--robot-id", default=os.environ.get("ROBOT_ID", "ur5e-01"))
    parser.add_argument("--frequency", type=float, default=125.0, help="RTDE samples per second")
    parser.add_argument(
        "--conf",
        default=os.environ.get("QDB_CLIENT_CONF", "ws::addr=localhost:9000;lazy_connect=on;"),
    )
    parser.add_argument("--flush-interval", type=float, default=1.0)
    args = parser.parse_args()

    con = connect(args.host, args.port, args.frequency)
    clock = ControllerClock()
    rows = 0
    with questdb.connect(args.conf, auto_flush="off") as db, db.sender() as sender:
        last_flush = last_report = time.monotonic()
        while True:
            s = con.receive()
            if s is None:
                print("RTDE connection lost, reconnecting", flush=True)
                con = connect(args.host, args.port, args.frequency)
                clock = ControllerClock()
                continue
            sender.row(
                "arm_state",
                symbols={
                    "robot_id": args.robot_id,
                    "robot_mode": ROBOT_MODE.get(s.robot_mode, str(s.robot_mode)),
                    "safety_mode": SAFETY_MODE.get(s.safety_mode, str(s.safety_mode)),
                },
                columns={
                    "program_running": s.runtime_state == RUNTIME_PLAYING,
                    "speed_scaling": s.speed_scaling,
                    "joint_pos": np.array(s.actual_q, dtype=np.float64),
                    "joint_vel": np.array(s.actual_qd, dtype=np.float64),
                    "joint_current": np.array(s.actual_current, dtype=np.float64),
                    "joint_temp": np.array(s.joint_temperatures, dtype=np.float64),
                    "tcp_pose": np.array(s.actual_TCP_pose, dtype=np.float64),
                    "tcp_force": np.array(s.actual_TCP_force, dtype=np.float64),
                    "received_at": TimestampNanos(time.time_ns()),
                },
                at=TimestampNanos(clock.to_wall_ns(s.timestamp)),
            )
            rows += 1
            now = time.monotonic()
            if now - last_flush >= args.flush_interval:
                sender.flush()
                last_flush = now
            if now - last_report >= 60:
                print(f"{rows} samples written, controller clock rate {clock.rate:.4f}", flush=True)
                last_report = now


if __name__ == "__main__":
    main()
