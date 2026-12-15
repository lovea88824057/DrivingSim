"""Waymo 002, front camera. Reproduce the original 672x384 observation without encoding."""

import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from drivingsim import SceneEditor, settings
from drivingsim.config import save
from drivingsim.traffic import yaw_rotation


def audit(env, root, reference, previous):
    root.mkdir(exist_ok=False, parents=True)
    i = env.cfg.start
    ego = env.poses[i]
    original = next(v for v in env.catalog["tracks"][i]["actors"] if v["track_id"] == 4)
    src = np.array(original["world_pose"])
    lateral = src.copy()
    local = np.linalg.inv(ego) @ src
    lateral[:3, 3] -= ego[:3, 1] * local[1, 3]
    closer = lateral.copy()
    closer[:3, 3] += ego[:3, 0] * (18 - local[0, 3])
    env.move_agent(4, 18)
    script = np.asarray(env.plan(i)["overrides"][0]["world_pose"])
    align = script.copy()
    centers = env.worker.info["front_centers"]
    cam = np.r_[centers[i], 1.0]
    angles = []
    for tr, center in zip(env.catalog["tracks"], centers):
        obj = next((v for v in tr["actors"] if v["track_id"] == 4), None)
        if obj is None:
            continue
        c = np.linalg.inv(obj["world_pose"]) @ np.r_[center, 1.0]
        angles.append(np.degrees(np.arctan2(c[1], -c[0])))

    def angle(p):
        c = np.linalg.inv(p) @ cam
        return np.arctan2(c[1], -c[0])

    align[:3, :3] = yaw_rotation(angle(src) - angle(script)) @ align[:3, :3]
    result = dict(estimated_log_azimuth_range_deg=[min(angles), max(angles)], views={})

    def compare(a, b):
        err = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
        return dict(mae=float(err.mean()), peak=float(err.max()), over_1=int((err > 1).sum()))

    for name, pose in [
        ("original", None),
        ("same", src),
        ("lateral", lateral),
        ("closer", closer),
        ("script", script),
        ("aligned", align),
    ]:
        changes = [] if pose is None else [dict(track_id=4, world_pose=pose.tolist())]
        packet = env.worker.render(
            i, ego, "check", camera_ids=[0], full_front=True, actor_overrides=changes
        )[0]
        assert not packet["painted_actor_ids"].size
        rgb = packet["images"][0]
        Image.fromarray(rgb).save(root / (name + ".png"))
        if pose is None:
            baseline = rgb
            pose = src
        if name == "same":
            result["original_vs_same"] = compare(baseline, rgb)
        if name == "script" and previous:
            result["previous_vs_current"] = compare(Image.open(previous).convert("RGB"), rgb)
        center = packet["intrinsics"][0] @ (packet["camera_from_world"][0] @ pose[:, 3])[:3]
        result["views"][name] = dict(
            azimuth_deg=float(np.degrees(angle(pose))),
            center_xy=(center[:2] / center[2]).tolist(),
            pose=pose,
        )
    if reference:
        comparisons = []
        for idx in range(i, i + 31, 5):
            packet = env.worker.render(
                idx,
                env.poses[idx],
                "native",
                camera_ids=[0],
                training_view=True,
                include_original=True,
            )[0]
            srcframe = env.catalog["tracks"][idx]["source_frame"]
            a = packet["images"][0]
            b = packet["original_images"][0]
            native = Image.open(reference / f"{srcframe:06d}_0_rgb.png").convert("RGB")
            comparisons.append(
                dict(frame=idx, bridge_vs_saved_sg=compare(a, native), log_vs_sg=compare(a, b))
            )
        result["training_view"] = comparisons
    save(root / "audit.json", result)
    write_report(root, result)
    print(result["original_vs_same"], result.get("previous_vs_current"))


def write_report(root, result):
    template = (Path(__file__).resolve().parents[1] / "drivingsim/ui/quality.html").read_text(
        encoding="utf8"
    )
    payload = json.loads((root / "audit.json").read_text()) if result is None else result
    (root / "index.html").write_text(
        template.replace("/*DATA*/", json.dumps(payload, default=lambda x: x.tolist())),
        encoding="utf8",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="waymo002.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as work, SceneEditor(settings(args.config), work) as env:
        audit(env, args.out, args.reference, args.previous)
