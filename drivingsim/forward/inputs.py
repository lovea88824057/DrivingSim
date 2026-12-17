"""Front-camera inputs for StreetForward. Use recorded camera time, never file order across cameras."""

import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Clip:
    paths: list
    frames: list
    times: np.ndarray
    poses: np.ndarray
    cameras: np.ndarray
    K: np.ndarray
    size: tuple

    def __post_init__(self):
        n = len(self.paths)
        if (
            n < 2
            or len(self.frames) != n
            or self.times.shape != (n,)
            or not (np.diff(self.times) > 0).all()
        ):
            raise ValueError("Need at least two front frames with increasing timestamps")
        if (
            self.poses.shape != (n, 4, 4)
            or self.cameras.shape != (n, 4, 4)
            or self.K.shape != (n, 3, 3)
        ):
            raise ValueError("Expected one ego pose, camera pose and intrinsic per timestamp")
        if not all(np.isfinite(v).all() for v in (self.times, self.poses, self.cameras, self.K)):
            raise ValueError("Invalid calibration or time")
        for p in self.paths:
            if not p.is_file():
                raise FileNotFoundError(p)
        self.times = self.times - self.times[0]

    def metadata(self):
        return dict(
            frames=self.frames,
            seconds=self.times,
            world_from_ego=self.poses,
            world_from_camera=self.cameras,
            K=self.K,
            source_wh=self.size,
            files=[str(p) for p in self.paths],
        )


def load_clip(root, start, count, stride, log=False):
    """Read either a processed Waymo sequence or one DrivingSim generator clip."""
    root = Path(root).expanduser().resolve()
    if start < 0 or count < 2 or stride < 1:
        raise ValueError("start >= 0, count >= 2 and stride >= 1 required")
    ids = list(range(start, start + count * stride, stride))
    manifest = root / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf8"))
        if ids[-1] >= len(data["frames"]):
            raise ValueError("Clip window extends past the last exported frame")
        c = data["cameras"].index(0)
        rows = [data["frames"][i] for i in ids]
        folder = root / "log" if log else root
        return Clip(
            [folder / f"{i:04d}_0.png" for i in ids],
            [r["source_frame"] for r in rows],
            np.array([r["camera_times"][c] for r in rows]),
            np.array([r["world_from_ego"] for r in rows]),
            np.linalg.inv(np.array([r["camera_from_world"][c] for r in rows])),
            np.array([r["intrinsics"][c] for r in rows]),
            tuple(data["image_wh"]),
        )
    if log:
        raise ValueError(
            "--log selects base/log in a DrivingSim clip. Raw Waymo already uses the log."
        )
    ts = json.loads((root / "timestamps.json").read_text())["FRONT"]
    paths = [root / f"images/{i:06d}_0.png" for i in ids]
    from PIL import Image

    with Image.open(paths[0]) as first:
        size = first.size
    vehicle = np.stack([np.loadtxt(root / f"ego_pose/{i:06d}_0.txt") for i in ids])
    # Preserve the Waymo axes, subtract a single origin for fp32 precision.
    vehicle[:, :3, 3] -= vehicle[0, :3, 3].copy()
    cam = vehicle @ np.loadtxt(root / "extrinsics/0.txt")
    fx, fy, cx, cy = np.loadtxt(root / "intrinsics/0.txt").ravel()[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return Clip(
        paths,
        ids,
        np.array([ts[f"{i:06d}"] for i in ids]),
        vehicle,
        cam,
        np.tile(K, (count, 1, 1)),
        size,
    )


def units_per_meter(log_poses, predicted):
    real = np.linalg.norm(np.diff(log_poses[:, :3, 3], axis=0), axis=-1)
    recon = np.linalg.norm(np.diff(predicted[:, :3, 3], axis=0), axis=-1)
    valid = (real > 0.05) & (recon > 1e-7) & np.isfinite(recon)
    if not valid.any():
        return None
    return float(np.median(recon[valid] / real[valid]))


def novel_pose(log_ego, log_camera, predicted_camera, new_ego, scale):
    """Apply a metric ego *delta* in camera-local coordinates, respecting the lever arm."""
    new_ego = np.asarray(new_ego, dtype=float)
    if (
        new_ego.shape != (4, 4)
        or not np.isfinite(new_ego).all()
        or not np.allclose(new_ego[3], [0, 0, 0, 1])
        or not np.allclose(new_ego[:3, :3].T @ new_ego[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(new_ego[:3, :3]) < 0
    ):
        raise ValueError("Expected rigid world_from_ego")
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("No translation scale available for this sequence")
    delta = np.linalg.inv(log_camera) @ new_ego @ np.linalg.inv(log_ego) @ log_camera
    delta[:3, 3] *= scale
    return predicted_camera @ delta
