"""Write a Compose file for a fleet of N simulated robots.

    python3 fleet.py --robots 50 --path native --flush-interval 1
    docker compose -f fleet.yml up -d

Each robot is the same container as in docker-compose.yml, running
robot.launch.py. With --path bridge, the robots run without their native
ingester and one central rosbridge_ingest.py reads all of them.

The robots write to the QuestDB started by docker-compose.yml on this machine,
or to the one given with --questdb. Either way, its tables must already exist:
start it with `docker compose up -d questdb tables`, and build the images with
`docker compose build` first.
"""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robots", type=int, required=True, help="number of robots")
    parser.add_argument("--path", choices=["native", "bridge"], default="native",
                        help="native: an ingester on every robot; bridge: one central rosbridge ingester (default: native)")
    parser.add_argument("--flush-interval", type=float, default=1.0,
                        help="seconds between flushes, so between commits (default: 1)")
    parser.add_argument("--questdb", default="questdb",
                        help="QuestDB host. Default: the questdb service of docker-compose.yml on this machine")
    parser.add_argument("--out", default="fleet.yml", help="file to write (default: fleet.yml)")
    args = parser.parse_args()

    local = args.questdb == "questdb"
    width = max(2, len(str(args.robots)))
    ids = [f"robot_{i:0{width}d}" for i in range(1, args.robots + 1)]
    native = "true" if args.path == "native" else "false"

    services = {}
    for robot_id in ids:
        host = robot_id.replace("_", "-")
        services[host] = {
            "image": "ros2-questdb/robot:jazzy",
            "container_name": f"ros2-questdb-fleet-{host}",
            "hostname": host,
            "restart": "unless-stopped",
            "command": (
                f"ros2 launch robot.launch.py robot_id:={robot_id} native_ingest:={native}"
                f" record_bag:=false flush_interval:={args.flush_interval:g}"
            ),
            "environment": {
                "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
                "QDB_CLIENT_CONF": f"ws::addr={args.questdb}:9000;lazy_connect=on;sf_dir=/var/lib/telemetry;",
            },
        }
    if args.path == "bridge":
        services["bridge-ingest"] = {
            "image": "ros2-questdb/bridge-ingest",
            "container_name": "ros2-questdb-fleet-bridge-ingest",
            "restart": "unless-stopped",
            "command": f"python rosbridge_ingest.py --flush-interval {args.flush_interval:g}",
            "environment": {
                "ROBOTS": ",".join(f"{r}={r.replace('_', '-')}:9090" for r in ids),
                "QDB_CLIENT_CONF": f"ws::addr={args.questdb}:9000;lazy_connect=on;",
            },
        }

    compose = {"name": "ros2-questdb-fleet", "services": services}
    if local:
        # Join the network of docker-compose.yml, where the questdb service is.
        compose["networks"] = {"default": {"name": "ros2-questdb_default", "external": True}}

    with open(args.out, "w") as f:
        json.dump(compose, f, indent=2)
        f.write("\n")
    print(f"Wrote {args.out}: {args.robots} robots, {args.path} path, flush every {args.flush_interval:g} s")


if __name__ == "__main__":
    main()
