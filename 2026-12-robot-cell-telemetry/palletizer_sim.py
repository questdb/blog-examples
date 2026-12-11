#!/usr/bin/env python3
"""Simulated palletizing arm that publishes its state over MQTT.

ABB's IoT Gateway can publish data from an ABB robot controller to an MQTT
broker, with the topic and message format set by templates you write. This
simulator stands in for such a setup. It publishes one flat JSON message ten
times a second to cell/abb-pal-01/state:

    {"ts": 1765000000123456789, "robot_id": "abb-pal-01",
     "controller_state": "motors_on", "op_mode": "AUTO",
     "program_state": "running", "speed_ratio": 100, "cycle_count": 412,
     "layer": 3, "tcp_speed": 1480.2,
     "joint_pos": [12.1, 35.4, 20.2, -5.0],
     "motor_temp": [41.2, 44.8, 43.9, 38.1]}

The format is ours, not one that ABB prescribes. We kept it flat, with the
time the reading was taken in nanoseconds, so a streaming pipeline can turn
it into a row without a transform step.

The arm has four axes, as palletizers often do. It picks a box every six
seconds or so, stacks ten boxes per layer and five layers per pallet, then
waits for an empty pallet. Every four minutes someone walks into the
palletizing area: the safety light curtain trips, and the controller sits in
a guard stop for 20 seconds with the program stopped.
"""

import argparse
import json
import math
import os
import random
import time

import paho.mqtt.client as mqtt

ROBOT_ID = "abb-pal-01"
TOPIC = f"cell/{ROBOT_ID}/state"
HZ = 10
CYCLE_S = 6.0
BOXES_PER_LAYER = 10
LAYERS_PER_PALLET = 5
PALLET_CHANGE_S = 25.0
GUARD_STOP_EVERY_S = 240
GUARD_STOP_FOR_S = 20


class Palletizer:
    def __init__(self):
        self.cycle_count = 0
        self.boxes_on_pallet = 0
        self.phase = 0.0  # seconds into the current pick-and-place cycle
        self.pallet_wait = 0.0
        self.joint_pos = [0.0, 30.0, 20.0, 0.0]
        self.motor_temp = [38.0, 40.0, 40.0, 36.0]

    def step(self, now_s, dt):
        guard_stop = (now_s % GUARD_STOP_EVERY_S) >= GUARD_STOP_EVERY_S - GUARD_STOP_FOR_S
        moving = False
        if guard_stop:
            controller_state, program_state = "guard_stop", "stopped"
        elif self.pallet_wait > 0:
            controller_state, program_state = "motors_on", "running"
            self.pallet_wait = max(0.0, self.pallet_wait - dt)
        else:
            controller_state, program_state = "motors_on", "running"
            moving = True
            self.phase += dt
            if self.phase >= CYCLE_S:
                self.phase -= CYCLE_S
                self.cycle_count += 1
                self.boxes_on_pallet += 1
                if self.boxes_on_pallet >= BOXES_PER_LAYER * LAYERS_PER_PALLET:
                    self.boxes_on_pallet = 0
                    self.pallet_wait = PALLET_CHANGE_S

        layer = self.boxes_on_pallet // BOXES_PER_LAYER + 1
        tcp_speed = 0.0
        if moving:
            # swing from the infeed to the pallet and back; the place height
            # drops as the stack grows
            u = 2 * math.pi * self.phase / CYCLE_S
            self.joint_pos = [
                85.0 * math.sin(u / 2) ** 2 - 40.0,
                30.0 + 12.0 * math.sin(u) - 2.0 * layer,
                20.0 + 10.0 * math.cos(u) + 2.5 * layer,
                45.0 * math.sin(u / 2) ** 2,
            ]
            tcp_speed = abs(1800.0 * math.sin(u)) + random.gauss(0, 10)
        # motors warm while moving and cool towards ambient while stopped
        for i, base in enumerate((38.0, 40.0, 40.0, 36.0)):
            target = base + (9.0 if moving else 0.0)
            self.motor_temp[i] += (target - self.motor_temp[i]) * 0.002

        return {
            "robot_id": ROBOT_ID,
            "controller_state": controller_state,
            "op_mode": "AUTO",
            "program_state": program_state,
            "speed_ratio": 100,
            "cycle_count": self.cycle_count,
            "layer": layer,
            "tcp_speed": round(max(tcp_speed, 0.0), 1),
            "joint_pos": [round(p + random.gauss(0, 0.01), 3) for p in self.joint_pos],
            "motor_temp": [round(t + random.gauss(0, 0.05), 2) for t in self.motor_temp],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MQTT_PORT", "1883")))
    args = parser.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{ROBOT_ID}-publisher")
    while True:
        try:
            client.connect(args.broker, args.port)
            break
        except OSError as e:
            print(f"Waiting for the broker: {e}", flush=True)
            time.sleep(1)
    client.loop_start()
    print(f"Publishing {TOPIC} to {args.broker}:{args.port}", flush=True)

    arm = Palletizer()
    dt = 1.0 / HZ
    next_at = time.time()
    while True:
        ts = time.time_ns()
        msg = {"ts": ts, **arm.step(ts / 1e9, dt)}
        client.publish(TOPIC, json.dumps(msg), qos=1)
        next_at += dt
        time.sleep(max(0.0, next_at - time.time()))


if __name__ == "__main__":
    main()
