"""Everything that runs on one robot.

    ros2 launch robot.launch.py robot_id:=robot_01 native_ingest:=true record_bag:=false flush_interval:=1

Starts, in the robot's own ROS graph:

- robot_sim.py, standing in for the robot's drivers
- rosbridge, serving the graph as JSON over a WebSocket on port 9090
- native_ingest.py, writing the robot's telemetry to QuestDB, when
  native_ingest:=true, flushing every flush_interval seconds
- a rosbag recorder, keeping /odom, /imu and /battery on the robot's disk in
  /var/lib/rosbags, when record_bag:=true. rosbag_backfill.py writes whatever
  the rosbridge path missed from these files.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_id = LaunchConfiguration("robot_id")
    return LaunchDescription([
        DeclareLaunchArgument("robot_id", default_value="robot_01"),
        DeclareLaunchArgument("native_ingest", default_value="true"),
        DeclareLaunchArgument("record_bag", default_value="false"),
        DeclareLaunchArgument("flush_interval", default_value="1"),
        ExecuteProcess(
            cmd=["python3", "robot_sim.py", "--robot-id", robot_id],
            name="robot_sim",
            output="screen",
        ),
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(
                PathJoinSubstitution(
                    [FindPackageShare("rosbridge_server"), "launch", "rosbridge_websocket_launch.xml"]
                )
            ),
        ),
        ExecuteProcess(
            cmd=[
                "python3", "native_ingest.py", "--robot-id", robot_id,
                "--flush-interval", LaunchConfiguration("flush_interval"),
            ],
            name="native_ingest",
            output="screen",
            condition=IfCondition(LaunchConfiguration("native_ingest")),
        ),
        # A new folder per launch, one file every 30 s. Only closed files can
        # be read, so a short split means a gap can be backfilled sooner.
        ExecuteProcess(
            cmd=["ros2", "bag", "record", "--max-bag-duration", "30", "--topics", "/odom", "/imu", "/battery"],
            cwd="/var/lib/rosbags",
            name="rosbag_record",
            output="screen",
            condition=IfCondition(LaunchConfiguration("record_bag")),
        ),
    ])
