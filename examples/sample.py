"""Run from any folder using the chosen model's Python, after editable install."""

import argparse
from pathlib import Path
import tempfile
from drivingsim import DrivingEnv, scenario, settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("planner", choices=["sparsedrive", "simwam"])
    ap.add_argument("--distance", type=float, default=24)
    ap.add_argument("--config", default=Path(__file__).resolve().parents[1] / "waymo002.json")
    args = ap.parse_args()
    if args.planner == "sparsedrive":
        from drivingsim.policies.sparsedrive import SparseDrive as Adapter
    else:
        from drivingsim.policies.simwam import SimWAM as Adapter
    cfg = settings(args.config)
    with tempfile.TemporaryDirectory() as work, DrivingEnv(cfg, work) as env:
        policy = Adapter.load(cfg)
        spec = scenario("lead_brake", args.distance)
        for event in spec["events"]:
            if event["type"] == "brake":
                event["acceleration_mps2"] = -3.5
        episode = env.rollout(policy, spec)
        print(episode.metrics)


if __name__ == "__main__":
    main()
