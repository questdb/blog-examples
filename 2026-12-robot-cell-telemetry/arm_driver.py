#!/usr/bin/env python3
"""Start the simulated arm and run a pick-and-place loop on it.

On a real cell an operator or a PLC starts the robot program. In URSim, this
script does it: it powers the arm on and releases the brakes through the
dashboard server (port 29999), then sends a URScript program to the
secondary interface (port 30002), which runs it at once.

The program moves between a pick and a place position forever. Every fifth
part is heavier, so the joint currents rise on those cycles, which gives the
queries something to find.
"""

import argparse
import os
import socket
import time

PROGRAM = """
def cell_loop():
  pick = [0.0, -1.2, 1.6, -1.97, -1.57, 0.0]
  above_pick = [0.0, -1.35, 1.45, -1.67, -1.57, 0.0]
  place = [1.57, -1.2, 1.6, -1.97, -1.57, 0.0]
  above_place = [1.57, -1.35, 1.45, -1.67, -1.57, 0.0]
  part = 0
  while True:
    part = part + 1
    movej(above_pick, a=1.4, v=1.05)
    movel(pick, a=0.5, v=0.25)
    if part % 5 == 0:
      set_payload(4.5)
    else:
      set_payload(1.0)
    end
    sleep(0.3)
    movel(above_pick, a=0.5, v=0.25)
    movej(above_place, a=1.4, v=1.05)
    movel(place, a=0.5, v=0.25)
    set_payload(0.0)
    sleep(0.3)
    movel(above_place, a=0.5, v=0.25)
  end
end
"""


def dashboard(host):
    while True:
        try:
            s = socket.create_connection((host, 29999), timeout=10)
            f = s.makefile("rw")
            if f.readline().strip():  # empty until the controller is up
                return f
            s.close()
        except OSError as e:
            print(f"Waiting for the dashboard server: {e}", flush=True)
        time.sleep(3)


def command(f, cmd):
    f.write(cmd + "\n")
    f.flush()
    reply = f.readline().strip()
    print(f"{cmd} -> {reply}", flush=True)
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=os.environ.get("ROBOT_HOST", "localhost"))
    args = parser.parse_args()

    f = dashboard(args.host)
    # PolyScope keeps loading after the dashboard server answers, and ignores
    # "power on" until it's ready, so repeat it until the arm is powered.
    while "IDLE" not in command(f, "robotmode"):
        command(f, "power on")
        time.sleep(3)
    while "RUNNING" not in command(f, "robotmode"):
        command(f, "brake release")
        time.sleep(3)

    with socket.create_connection((args.host, 30002), timeout=10) as s:
        s.sendall(PROGRAM.encode())
    print("Pick-and-place program sent", flush=True)
    time.sleep(3)
    command(f, "programState")


if __name__ == "__main__":
    main()
