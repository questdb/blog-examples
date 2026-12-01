"""Everything that runs on one robot.

    ros2 launch robot.launch.py robot_id:=robot_01 native_ingest:=true

Starts, in the robot's own ROS graph:

- robot_sim.py, standing in for the robot's drivers
- rosbridge, serving the graph as JSON over a WebSocket on port 9090
- native_ingest.py, writing the robot's telemetry to QuestDB, when
  native_ingest:=true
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
            cmd=["python3", "native_ingest.py", "--robot-id", robot_id],
            name="native_ingest",
            output="screen",
            condition=IfCondition(LaunchConfiguration("native_ingest")),
        ),
    ])
