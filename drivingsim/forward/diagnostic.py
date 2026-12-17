"""Exercise upstream gsplat using trusted local Waymo depth maps, without model weights."""

import numpy as np
from PIL import Image
from .backend import StreetForwardScene


def lidar_scene(clip, height, width, *, trust_local_depth=False):
    if not trust_local_depth:
        raise ValueError(
            "Waymo depth files contain pickle. Only use --trust-local-depth on trusted local data."
        )
    import torch
    from scipy.spatial.transform import Rotation
    from streetforward.models.gs_modules.renderer import GaussianRenderer
    from streetforward.models.gs_modules.types import DynamicGaussians

    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=torch.float32)

    def points(i):
        path = clip.paths[i]
        depth_file = path.parents[1] / "lidar_depth" / (path.stem + ".npy")
        data = np.load(depth_file, allow_pickle=True).item()
        y, x = np.nonzero(data["mask"])
        z = data["value"].reshape(-1)
        if len(x) != len(z) or not np.all(np.isfinite(z) & (z > 0)):
            raise ValueError(f"Invalid depth in {depth_file}")
        with Image.open(path) as image:
            colors = np.asarray(image.convert("RGB"))[y, x] / 255.0
        K = clip.K[i]
        rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(K).T
        cam = clip.cameras[i]
        xyz = (rays * z[:, None]) @ cam[:3, :3].T + cam[:3, 3]
        quat = np.roll(Rotation.from_matrix(cam[:3, :3]).as_quat(), 1)
        return (
            dict(
                mean=xyz,
                rotation=np.tile(quat, (len(z), 1)),
                base_color=colors,
                scale=z[:, None] * 6 / np.array([K[0, 0], K[1, 1]]),
                mu_t=np.full((len(z), 1), clip.times[i]),
            ),
            z,
        )

    def pack(rows):
        fields = {k: tensor(np.stack([row[k] for row in rows])) for k in rows[0]}
        zeros = torch.zeros_like(fields["mean"])
        ones = torch.ones_like(fields["mu_t"])
        return DynamicGaussians(
            **fields, opacity=ones * 0.9, cov_t=ones, shs=zeros, vel=zeros, vel_bw=zeros
        )

    # This split tests both renderer branches. It carries no semantic or velocity labels.
    near = []
    for i in range(len(clip.paths)):
        fields, z = points(i)
        if i == 0:
            far = {k: v[z >= 45] for k, v in fields.items()}
        near.append({k: v[z < 45] for k, v in fields.items()})
    n = min(len(row["mean"]) for row in near)
    if not n or not len(far["mean"]):
        raise ValueError("Need returns on both sides of 45 m")
    for row in near:
        indices = np.linspace(0, len(row["mean"]) - 1, n, dtype=int)
        for k in row:
            row[k] = row[k][indices]
    K = np.diag([width / clip.size[0], height / clip.size[1], 1.0]) @ clip.K
    pred = dict(
        timestamps=tensor(clip.times[None, :, None]),
        camera_poses=tensor(clip.cameras[None]),
        camera_intrinsics=tensor(K[None]),
        gaussians=pack([far]),
        dynamic_gaussians=pack(near),
    )
    meta = dict(
        clip.metadata(),
        render_hw=[height, width],
        backend="lidar_renderer_check",
        geometry="Waymo LiDAR, first-frame far points and time-anchored near points, zero velocity",
    )
    return StreetForwardScene(meta, pred, GaussianRenderer())
