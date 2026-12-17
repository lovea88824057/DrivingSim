"""Offline scene reconstruction, rendering and optional front camera policy replay."""

import argparse
import os
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

from ..config import save, settings
from . import StreetForwardScene, StreetForwardReplay, load_clip
from .backend import prepare, require_weights
from .diagnostic import lidar_scene


def run_policy(scene, out, config):
    from dataclasses import replace
    from ..policies.simwam import SimWAM
    import torch

    cfg = settings(config)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    env = StreetForwardReplay(scene)
    obs = env.reset()
    policy = SimWAM.load(cfg)
    policy.reset()
    rows = []
    while True:
        i = env.i
        rgb = Image.fromarray(obs.packet["images"][0]).resize((672, 384), Image.Resampling.BILINEAR)
        rgb.save(out / f"{i:04d}.png")
        # Match DrivingEnv's full front resize. SimWAM consumes only RGB and proprioception.
        packet = dict(images=np.array(rgb)[None])
        reference = scene.render(i)["images"][0]
        Image.fromarray(reference).resize(rgb.size, Image.Resampling.BILINEAR).save(
            out / f"source_{i:04d}.png"
        )
        offset = np.linalg.inv(scene.poses[i]) @ env.pose
        row = dict(
            frame=obs.frame,
            seconds=obs.t,
            pose=env.pose,
            speed_mps=env.speed,
            delta_forward_left_m=offset[:2, 3],
        )
        rows.append(row)
        if not obs.active:
            break
        plan = policy(replace(obs, packet=packet))
        row["plan_forward_left_m"] = plan
        obs, _ = env.step(plan)
    from .viewer import write_viewer

    record = dict(backend=scene.meta["backend"], policy="SimWAM", frames=rows)
    save(out / "rollout.json", record)
    write_viewer(out, record, scene.meta, 0)
    print("SimWAM", scene.meta["backend"], len(rows) - 1, "steps", out / "rollout.json")


def export(scene, out, between, right):
    poses, K, times = scene.trajectory(between)
    rows = []
    if right and scene.scale is None:
        raise ValueError("No metric scale for camera displacement")
    for i in range(poses.shape[1]):
        pose = poses[0, i].clone().float()
        if right:
            pose[:3, 3] += pose[:3, 0] * (scene.scale * right)
        packet = scene.render_camera(pose, K[0, i], times[0, i, 0])
        rgb, alpha, depth = packet["images"][0], packet["alpha"], packet["depth"]
        if not np.isfinite(alpha).all() or not np.isfinite(depth).all():
            raise RuntimeError("Non-finite alpha or depth")
        stem = f"{i:04d}"
        Image.fromarray(rgb).save(out / f"{stem}.png")
        Image.fromarray((alpha.clip(0, 1) * 255).round().astype("uint8")).save(
            out / f"{stem}_alpha.png"
        )
        np.save(out / f"{stem}_depth.npy", depth)
        rows.append(
            dict(
                seconds=packet["timestamp"],
                K=packet["intrinsics"][0],
                camera_from_scene=packet["camera_from_scene"][0],
                mean_alpha=float(alpha.mean()),
                source_frame=(
                    scene.meta["frames"][i // (between + 1)] if i % (between + 1) == 0 else None
                ),
            )
        )
    record = dict(
        backend=scene.meta["backend"], units_per_meter=scene.scale, right_m=right, frames=rows
    )
    save(out / "views.json", record)
    return record


def execute(args):
    out = args.out or Path("runs") / (
        "sf_" + args.action + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    if out.exists():
        raise FileExistsError(f"Choose a new output directory, {out} exists")
    if getattr(args, "between", 0) < 0:
        raise ValueError("--between must be nonnegative")
    if not np.isfinite(getattr(args, "right_m", 0.0)):
        raise ValueError("--right-m must be finite")
    if args.action in ("render", "simwam"):
        scene = StreetForwardScene.open(args.cache)
        out.mkdir(parents=True, exist_ok=False)
        if args.action == "simwam":
            return run_policy(scene, out, args.config)
        record = export(scene, out, args.between, args.right_m)
    else:
        if args.action == "infer":
            require_weights(args.checkpoint)
        args.source = args.source.expanduser()
        if args.action == "render-check" and (args.source / "manifest.json").exists():
            raise ValueError("render-check needs a trusted raw Waymo source with lidar_depth")
        start = (
            args.start
            if args.start is not None
            else (0 if (args.source / "manifest.json").exists() else 118)
        )
        clip = load_clip(args.source, start, args.count, args.stride, args.log)
        if args.action == "infer":
            scene = StreetForwardScene.infer(
                clip, args.checkpoint, *args.resize, threshold=args.threshold
            )
        else:
            images, times = prepare(clip, *args.resize)
            print("RGB", tuple(images.shape), "seconds", times.flatten().tolist())
            if args.action == "prepare":
                out.mkdir(parents=True, exist_ok=False)
                save(out / "inputs.json", dict(clip.metadata(), shape=list(images.shape)))
                print(out / "inputs.json")
                return
            scene = lidar_scene(clip, *args.resize, trust_local_depth=args.trust_local_depth)
        out.mkdir(parents=True, exist_ok=False)
        scene.persist(out / "cache")
        before = scene.render(0)["images"]
        del scene
        scene = StreetForwardScene.open(out / "cache")
        after = scene.render(0)["images"]
        error = int(np.max(np.abs(before.astype(int) - after.astype(int))))
        if error > 1 or not after.any():
            raise RuntimeError(f"Empty render or cache mismatch, max RGB error {error}")
        save(out / "verification.json", dict(backend=scene.meta["backend"], max_rgb_error=error))
        record = export(scene, out, args.between, 0.0)
    from .viewer import write_viewer

    write_viewer(out, record, scene.meta, args.between)
    print(record["backend"], len(record["frames"]), "frames", out / "index.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ["prepare", "render-check", "infer", "render", "simwam"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", type=Path)
        if name in ("render", "simwam"):
            cmd.add_argument("--cache", type=Path, required=True)
        else:
            cmd.add_argument(
                "--source", type=Path, default=Path.home() / "sg_run/data/waymo/training/002"
            )
            cmd.add_argument("--start", type=int)
            cmd.add_argument("--count", type=int, default=4)
            cmd.add_argument("--stride", type=int, default=1)
            cmd.add_argument("--log", action="store_true")
            cmd.add_argument("--resize", nargs=2, type=int, default=(336, 504), metavar=("H", "W"))
        if name in ("render-check", "infer", "render"):
            cmd.add_argument("--between", type=int, default=0)
        if name == "render-check":
            cmd.add_argument("--trust-local-depth", action="store_true", required=True)
        if name == "infer":
            cmd.add_argument(
                "--checkpoint",
                type=Path,
                default=os.getenv("SF_CHECKPOINT", "../streetforward/ckpts/streetforward"),
            )
            cmd.add_argument("--threshold", type=float, default=0.01)
        if name == "render":
            cmd.add_argument("--right-m", type=float, default=0.0)
        if name == "simwam":
            cmd.add_argument("--config", default=os.getenv("DRIVINGSIM_CONFIG", "waymo002.json"))
    args = p.parse_args()
    try:
        execute(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
