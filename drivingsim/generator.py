"""Small matched datasets from log replay, with actual Gaussian scene-graph poses."""

from pathlib import Path
import itertools
import json
import re
import shutil
import subprocess
import tempfile
from PIL import Image
from .config import save
from .editor import SceneEditor


def encode(folder, count, fps):
    """Preview only. Keep the PNG camera grid unchanged, pad odd heights for 4:2:0."""
    import imageio_ffmpeg

    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(folder / "%04d_0.png"),
            "-frames:v",
            str(count),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-movflags",
            "+faststart",
            str(folder / "front.mp4"),
        ],
        check=True,
    )


def export_clip(
    editor, output, *, frames, stride, cameras, video=False, originals=False, ego_poses=None
):
    output = Path(output)
    if frames < 1 or stride < 1 or (ego_poses is not None and len(ego_poses) != frames):
        raise ValueError("Expected positive frames and stride and one pose per frame")
    indices = [editor.cfg.start + n * stride for n in range(frames)]
    poses = list(ego_poses) if ego_poses is not None else [None] * frames
    for idx, pose in zip(indices, poses):
        editor.plan(idx, pose)
    output.mkdir(parents=True, exist_ok=False)
    if originals:
        (output / "log").mkdir()
    records = []
    for j, (idx, pose) in enumerate(zip(indices, poses)):
        pkt = editor.render(idx, cameras, pose, originals)
        for k, cam in enumerate(cameras):
            name = f"{j:04d}_{cam}.png"
            Image.fromarray(pkt["images"][k]).save(output / name, compress_level=2)
            if originals:
                Image.fromarray(pkt["original_images"][k]).save(
                    output / "log" / name, compress_level=2
                )
        records.append(
            dict(
                front_view=editor.view_report(idx, pose),
                index=idx,
                source_frame=editor.catalog["tracks"][idx]["source_frame"],
                timestamp=float(pkt["timestamp"]),
                world_from_ego=editor.poses[idx] if pose is None else pose,
                camera_times=pkt["camera_times"],
                intrinsics=pkt["intrinsics"],
                camera_from_world=pkt["camera_from_world"],
                projection_mat=pkt["projection_mat"],
                world_from_lidar=pkt["world_from_lidar"],
                actor_ids=pkt["actor_state_ids"],
                world_from_actor=pkt["actor_state_poses"],
                painted_ids=pkt["painted_actor_ids"],
            )
        )
    fps = (
        (frames - 1) / (records[-1]["timestamp"] - records[0]["timestamp"])
        if frames > 1
        else 10 / stride
    )
    manifest = dict(
        scene=editor.cfg.scene,
        iteration=editor.cfg.iteration,
        cameras=list(cameras),
        fps=fps,
        image_wh=list(pkt["images"].shape[1:3][::-1]),
        assets=list(editor.assets.values()),
        edits=[vars(v) for v in editor.edits.values()],
        removed=sorted(editor.removed),
        frames=records,
    )
    if video:
        encode(output, frames, fps)
    save(output / "manifest.json", manifest)
    return manifest


def expand(spec):
    variants = list(spec.get("variants", []))
    for grid in spec.get("grids", []):
        keys = list(grid["values"])
        for i, values in enumerate(itertools.product(*grid["values"].values())):
            action = dict(grid["edit"])
            for key, value in zip(keys, values):
                if key == "braking":
                    action["events"] = [
                        dict(
                            type="brake",
                            start_s=grid.get("start_s", 1.0),
                            duration_s=grid.get("duration_s", 1.0),
                            acceleration_mps2=value,
                        )
                    ]
                else:
                    action[key] = value
            variants.append(dict(name=f"{grid['name']}_{i:03d}", edits=[action]))
    names = [v["name"] for v in variants]
    if len(names) != len(set(names)) or any(
        not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", n) or n in ("base", "log") for n in names
    ):
        raise ValueError("Invalid or duplicate clip name")
    return variants


def batch(editor, spec, output):
    root = Path(output)
    variants = expand(spec)
    frames, stride = spec.get("frames", 11), spec.get("stride", 1)
    args = dict(
        frames=frames,
        stride=stride,
        cameras=spec.get("cameras", [0]),
        video=spec.get("video", False),
    )
    root.mkdir(exist_ok=False, parents=True)
    info = dict(clips=[], rejected=[], cameras=args["cameras"], video=args["video"])
    for variant in [dict(name="base", edits=[]), *variants]:
        name = variant["name"]
        try:
            editor.configure(variant["edits"])
            for i in range(frames):
                report = editor.view_report(editor.cfg.start + i * stride)
                limit = spec.get("max_view_gap_deg")
                if limit is not None and any(a["nearest_angle_deg"] > limit for a in report):
                    raise ValueError(f"Front-view angle gap above {limit} deg at sample {i}")
        except ValueError as error:
            if name == "base":
                raise
            info["rejected"].append(dict(name=name, reason=str(error)))
            continue
        print("Rendering", name, flush=True)
        clip = editor.export(root / name, originals=name == "base", **args)
        if name == "base":
            info.update(
                t=[
                    round(r["timestamp"] - clip["frames"][0]["timestamp"], 4)
                    for r in clip["frames"]
                ],
                scene=clip["scene"],
                fps=clip["fps"],
                size=clip["image_wh"],
            )
        info["clips"].append(dict(variant, view=[f["front_view"] for f in clip["frames"]]))
        save(root / "batch.json", info)
    editor.clear()
    save(root / "batch.json", info)
    save(root / "recipe.json", spec)
    write_replay(root, info)
    return info


def write_replay(root, info):
    template = (Path(__file__).parent / "ui/twins.html").read_text(encoding="utf-8")
    payload = json.dumps(info, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (root / "index.html").write_text(template.replace("/*DATA*/", payload), encoding="utf-8")


def generate(cfg, spec, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as tmp, SceneEditor(cfg, Path(tmp) / "worker") as editor:
        # Keep WSL packet traffic and encoding on local Linux storage.
        info = batch(editor, spec, Path(tmp) / "dataset")
        shutil.copytree(Path(tmp) / "dataset", out)
    print(out / "index.html", len(info["clips"]), "accepted", info["rejected"])
    if len(info["clips"]) == 1 and info["rejected"]:
        raise ValueError("All edited clips rejected; see batch.json")
