#!/usr/bin/env python3
"""Simulated warehouse robot publishing standard ROS 2 telemetry.

This node stands in for a robot's drivers. It runs on the robot, in the
robot's own ROS graph, and publishes:

    /odom      nav_msgs/msg/Odometry          20 Hz
    /imu       sensor_msgs/msg/Imu           100 Hz
    /battery   sensor_msgs/msg/BatteryState    1 Hz

Every message carries a header stamp taken from the robot's clock when the
reading is produced. The ingesters use it as the designated timestamp in
QuestDB.

Each robot patrols its own aisle. Two robots misbehave, so the queries have
something to find:

- robot_03 develops a wheel bearing vibration: IMU noise grows steadily
  after the first minute.
- robot_05 gets stuck for 20 seconds every three minutes: it stops moving
  while its motors draw stall current.

Batteries drain far faster than real ones, so a robot goes to charge every
few minutes instead of every few hours.
"""

import argparse
import math
import os
import random
import re

import rclpy
from geometry_msgs.msg import Quaternion
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, Imu

IMU_HZ = 100
ODOM_EVERY = 5  # ticks: 20 Hz
BATTERY_EVERY = 100  # ticks: 1 Hz
MAX_STEP = 0.1  # s, longest time step the simulation takes at once

TURN_RATE = 1.0  # rad/s
LOW_BATTERY = 0.20
CHARGED = 0.95


def quaternion_from_yaw(yaw):
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Robot:
    def __init__(self, robot_id, index, rng, battery_drain):
        self.id = robot_id
        self.rng = rng
        self.battery_drain = battery_drain
        lane = 2.0 + 4.0 * (index - 1)
        # A loop around the aisle, as a list of waypoints
        self.waypoints = [(2.0, lane), (38.0, lane), (38.0, lane + 2.0), (2.0, lane + 2.0)]
        self.cruise = rng.uniform(0.9, 1.4)
        # Start somewhere along the loop, facing the next waypoint
        self.target = rng.randrange(len(self.waypoints))
        (x0, y0), (x1, y1) = self.waypoints[self.target - 1], self.waypoints[self.target]
        f = rng.random()
        self.x, self.y = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
        self.yaw = math.atan2(y1 - y0, x1 - x0)
        self.v = 0.0
        self.w = 0.0
        self.accel = 0.0
        self.battery = rng.uniform(0.45, 1.0)
        self.charging = False
        self.temperature = 28.0 + rng.uniform(-1.0, 1.0)

    def stalled(self, t):
        return self.id == "robot_05" and t % 180.0 > 160.0

    def vibration(self, t):
        """Standard deviation of the IMU noise, in m/s^2."""
        if self.id == "robot_03" and t > 60.0:
            return 0.05 + min(0.55, (t - 60.0) / 600.0)
        return 0.05

    def step(self, t, dt):
        if self.charging:
            v, w = 0.0, 0.0
            self.battery = min(1.0, self.battery + 4.0 * self.battery_drain * dt)
            if self.battery >= CHARGED:
                self.charging = False
        else:
            tx, ty = self.waypoints[self.target]
            dx, dy = tx - self.x, ty - self.y
            if math.hypot(dx, dy) < 0.15:
                self.target = (self.target + 1) % len(self.waypoints)
                tx, ty = self.waypoints[self.target]
                dx, dy = tx - self.x, ty - self.y
            heading_error = wrap(math.atan2(dy, dx) - self.yaw)
            if abs(heading_error) > 0.05:
                v, w = 0.0, math.copysign(TURN_RATE, heading_error)
            else:
                v, w = self.cruise, 2.0 * heading_error
            if self.stalled(t):
                v, w = 0.0, 0.0
            self.battery -= self.battery_drain * dt * (1.0 + v / self.cruise)
            if self.battery < LOW_BATTERY:
                self.charging = True

        self.accel = (v - self.v) / dt if dt > 0 else 0.0
        self.v, self.w = v, w
        self.yaw = wrap(self.yaw + w * dt)
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        target_temp = 28.0 + 1.5 * self.current(t)
        self.temperature += (target_temp - self.temperature) * dt / 60.0

    def current(self, t):
        if self.charging:
            return -5.0
        if self.stalled(t):
            return 12.0
        return 0.8 + 2.7 * (self.v / self.cruise) + 1.0 * abs(self.w)


class RobotSim(Node):
    def __init__(self, robot):
        super().__init__("robot_sim")
        self.robot = robot
        self.odom_pub = self.create_publisher(Odometry, "/odom", 50)
        self.imu_pub = self.create_publisher(Imu, "/imu", 200)
        self.battery_pub = self.create_publisher(BatteryState, "/battery", 10)
        self.start = self.get_clock().now()
        self.last = self.start
        self.ticks = 0
        self.create_timer(1.0 / IMU_HZ, self.tick)
        self.get_logger().info(f"{robot.id} publishing /odom, /imu and /battery")

    def tick(self):
        now = self.get_clock().now()
        # Cap the step: if the process was paused (a laptop asleep), carry on
        # from where the robot was instead of simulating the whole gap at once
        dt = min((now - self.last).nanoseconds / 1e9, MAX_STEP)
        t = (now - self.start).nanoseconds / 1e9
        self.last = now
        stamp = now.to_msg()
        self.ticks += 1
        r = self.robot
        r.step(t, dt)
        self.imu_pub.publish(self.imu_msg(t, stamp))
        if self.ticks % ODOM_EVERY == 0:
            self.odom_pub.publish(self.odom_msg(stamp))
        if self.ticks % BATTERY_EVERY == 0:
            self.battery_pub.publish(self.battery_msg(t, stamp))

    def imu_msg(self, t, stamp):
        r = self.robot
        noise = r.vibration(t)
        g = r.rng.gauss
        msg = Imu()
        msg.header.stamp = stamp
        msg.header.frame_id = "imu_link"
        msg.orientation = quaternion_from_yaw(r.yaw)
        msg.linear_acceleration.x = r.accel + g(0.0, noise)
        msg.linear_acceleration.y = r.v * r.w + g(0.0, noise)
        msg.linear_acceleration.z = 9.81 + g(0.0, noise)
        msg.angular_velocity.x = g(0.0, 0.002)
        msg.angular_velocity.y = g(0.0, 0.002)
        msg.angular_velocity.z = r.w + g(0.0, 0.005)
        return msg

    def odom_msg(self, stamp):
        r = self.robot
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = r.x
        msg.pose.pose.position.y = r.y
        msg.pose.pose.orientation = quaternion_from_yaw(r.yaw)
        msg.twist.twist.linear.x = r.v
        msg.twist.twist.angular.z = r.w
        return msg

    def battery_msg(self, t, stamp):
        r = self.robot
        msg = BatteryState()
        msg.header.stamp = stamp
        msg.header.frame_id = "battery"
        msg.voltage = 21.0 + 4.2 * r.battery
        msg.current = r.current(t)
        msg.percentage = r.battery
        msg.temperature = r.temperature
        msg.power_supply_status = (
            BatteryState.POWER_SUPPLY_STATUS_CHARGING
            if r.charging
            else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        )
        msg.present = True
        return msg


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--robot-id",
        default=os.environ.get("ROBOT_ID", "robot_01"),
        help="robot name, ending in its number, which picks its aisle (default: $ROBOT_ID or robot_01)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--battery-drain",
        type=float,
        default=0.0006,
        help="battery fraction drained per second while idle, twice that while driving (default: 0.0006)",
    )
    args, ros_args = parser.parse_known_args()

    m = re.search(r"(\d+)$", args.robot_id)
    index = int(m[1]) if m else 1
    robot = Robot(args.robot_id, index, random.Random(args.seed + index), args.battery_drain)

    rclpy.init(args=ros_args)
    node = RobotSim(robot)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
