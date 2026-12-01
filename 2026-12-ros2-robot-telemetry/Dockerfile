# One robot's software: ROS 2 Jazzy, rosbridge, the simulated drivers and
# the native QuestDB ingest node.
FROM ros:jazzy-ros-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ros-jazzy-rosbridge-server \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# A venv that can still see the ROS Python packages (rclpy, message types)
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "questdb==6.1.0"
ENV PATH=/opt/venv/bin:$PATH

RUN mkdir -p /var/lib/rosbags

WORKDIR /app
COPY robot.launch.py robot_sim.py native_ingest.py tables.py ./
