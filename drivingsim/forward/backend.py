"""StreetForward prediction and reusable camera queries, isolated from object editing."""

from dataclasses import fields
import json
from pathlib import Path
import numpy as np

from ..config import save
from .inputs import novel_pose, units_per_meter


def require_weights(root):
    root = Path(root).expanduser()
    missing = [n for n in ("config.json", "model.safetensors") if not (root / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {root}. Get authorized weights at "
            "https://huggingface.co/yzrcnnnn/streetforward or set SF_CHECKPOINT."
        )
    return root


def prepare(clip, height, width):
    from streetforward.io import load_image_sequence
    import torch

    images, size = load_image_sequence(clip.paths, (height, width))
    if tuple(size) != clip.size[::-1]:
        raise ValueError("Image size does not match metadata")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Invalid RGB input")
    return images[None], torch.tensor(clip.times, dtype=torch.float32)[None, :, None]


class StreetForwardScene:
    """An offline front-view clip with free camera queries. No synthetic object IDs."""

    def __init__(self, meta, prediction, renderer):
        self.meta = meta
        if meta["backend"] not in ("streetforward", "lidar_renderer_check"):
            raise ValueError("Unknown scene source")
        self.prediction = {
            key: prediction.get(key)
            for key in (
                "camera_poses",
                "camera_intrinsics",
                "timestamps",
                "gaussians",
                "dynamic_gaussians",
            )
        }
        self.renderer = renderer
        self.poses = np.asarray(meta["world_from_ego"])
        self.cameras = np.asarray(meta["world_from_camera"])
        self.times = np.asarray(meta["seconds"])
        self.size = meta["render_hw"]
        self.device = prediction["camera_poses"].device
        if self.times.ndim != 1 or len(self.times) < 2 or not np.all(np.diff(self.times) > 0):
            raise ValueError("Invalid scene timeline")
        if not np.allclose(
            prediction["timestamps"][0, :, 0].float().cpu().numpy(), self.times, atol=1e-5
        ):
            raise ValueError("Scene tensors and metadata have different timestamps")
        self.scale = units_per_meter(
            self.cameras, prediction["camera_poses"][0].float().cpu().numpy()
        )

    @classmethod
    def infer(cls, clip, checkpoint, height=336, width=504, threshold=0.01):
        checkpoint = require_weights(checkpoint)
        from streetforward import StreetForward, InferenceRenderOptions
        import torch

        images, times = prepare(clip, height, width)
        model = StreetForward.from_pretrained(checkpoint, device="cuda:0", dtype=None, strict=True)
        with (
            torch.no_grad(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            ),
        ):
            prediction = model.infer(
                images.cuda(),
                timestamps=times.cuda(),
                use_pred_sky_mask=True,
                motion_dynamic_mask_threshold=threshold,
                render_options=InferenceRenderOptions(render=False),
            )
        meta = dict(
            clip.metadata(),
            render_hw=[height, width],
            backend="streetforward",
            threshold=threshold,
            checkpoint=str(checkpoint),
            dynamic_mask=prediction.get("dynamic_mask_source"),
        )
        # Retain only the render head. The transformer can leave VRAM before policy loading.
        return cls(meta, prediction, model.renderer)

    def persist(self, out):
        """Store only the tensors required for repeated rendering, not the full transformer."""
        from safetensors.torch import save_file

        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        payload = {
            k: self.prediction[k] for k in ("timestamps", "camera_poses", "camera_intrinsics")
        }
        for group in ("gaussians", "dynamic_gaussians"):
            data = self.prediction.get(group)
            if data is not None:
                for f in fields(data):
                    value = getattr(data, f.name)
                    if value is not None:
                        payload[group + "." + f.name] = value
        save_file(
            {k: v.detach().cpu().contiguous().clone() for k, v in payload.items()},
            str(out / "scene.safetensors"),
        )
        save(
            out / "scene.json",
            dict(
                self.meta,
                units_per_meter=self.scale,
                white_bg=self.renderer.white_bg,
                znear=self.renderer.znear,
                zfar=self.renderer.zfar,
            ),
        )

    @classmethod
    def open(cls, path):
        from safetensors.torch import load_file
        from streetforward.models.gs_modules.types import DynamicGaussians
        from streetforward.models.gs_modules.renderer import GaussianRenderer

        path = Path(path)
        meta = json.loads((path / "scene.json").read_text())
        data = load_file(str(path / "scene.safetensors"), device="cuda:0")
        prediction = {k: data[k] for k in ("timestamps", "camera_poses", "camera_intrinsics")}
        for key in ("gaussians", "dynamic_gaussians"):
            members = {k.split(".", 1)[1]: v for k, v in data.items() if k.startswith(key + ".")}
            prediction[key] = DynamicGaussians(**members) if members else None
        renderer = GaussianRenderer(
            znear=meta["znear"], zfar=meta["zfar"], white_bg=meta["white_bg"]
        )
        return cls(meta, prediction, renderer)

    def trajectory(self, between=0):
        from streetforward.utils.inference_utils import interpolate_render_trajectory

        if not isinstance(between, int) or between < 0:
            raise ValueError("Invalid interpolation count")
        p = self.prediction
        values = (p["camera_poses"], p["camera_intrinsics"], p["timestamps"])
        if between == 0:
            return values
        return interpolate_render_trajectory(*values, frames_between=between)

    def render_camera(self, c2w, K, t):
        """Query one camera at a time, bounding rasterizer memory on a 12 GB card."""
        import torch
        from streetforward import StreetForward

        # Reuse upstream render defaults and aggregation without keeping the network in VRAM.
        class RenderHead:
            aggregate_dynamic_gaussians = StreetForward.aggregate_dynamic_gaussians
            render = StreetForward.render

        head = RenderHead()
        head.renderer = self.renderer
        p = self.prediction
        if not self.times[0] - 1e-5 <= float(t) <= self.times[-1] + 1e-5:
            raise ValueError("Outside the reconstructed time window")

        def tensor(x, shape):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32).reshape(shape)

        with torch.no_grad():
            out = head.render(
                p,
                render_intrinsics=tensor(K, (1, 1, 3, 3)),
                render_poses=tensor(c2w, (1, 1, 4, 4)),
                render_timestamps=tensor(t, (1, 1, 1)),
                height=self.size[0],
                width=self.size[1],
            )["renderings"]
            images = out.images[0, 0]
            if images.shape != (3, *self.size) or not torch.isfinite(images).all():
                raise RuntimeError("Unexpected StreetForward RGB output")
            rgb = images.clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            return dict(
                images=rgb[None],
                camera_ids=np.array([0]),
                timestamp=float(t),
                intrinsics=tensor(K, (1, 3, 3)).cpu().numpy(),
                camera_from_scene=np.linalg.inv(tensor(c2w, (1, 4, 4)).cpu().numpy()),
                depth=out.depths[0, 0, 0].float().cpu().numpy(),
                alpha=out.alphas[0, 0, 0].float().cpu().numpy(),
            )

    def render(self, index, ego_pose=None):
        if not 0 <= index < len(self.times):
            raise IndexError(index)
        poses, K, t = self.trajectory()
        pose = poses[0, index]
        if ego_pose is not None:
            pose = novel_pose(
                self.poses[index],
                self.cameras[index],
                pose.float().cpu().numpy(),
                ego_pose,
                self.scale,
            )
        return self.render_camera(pose, K[0, index], t[0, index, 0])
