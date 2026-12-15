"""Local SparseDrive Stage 2 adapter. Only loaded in the OpenMMLab process."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from .navigation import encode_command
from ..geometry import sensor_trajectory_to_ego


def build_policy(args, scratch):
    from mmcv import Config
    from mmcv.runner import wrap_fp16_model
    from mmdet.models import build_detector

    root = Path(args.sparsedrive_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import projects.mmdet3d_plugin  # noqa: F401 - registers model components

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    config = Config.fromfile(str(root / "projects/configs/sparsedrive_small_stage2.py"))
    model_config = config.model
    model_config.img_backbone.pretrained = None
    model_config.use_deformable_func = False
    num_cams = getattr(args, "num_cams", 3)
    # These learned anchors are included in the released checkpoint.
    for head_name in ["det_head", "map_head"]:
        head_config = model_config.head[head_name]
        anchor_key = f"head.{head_name}.instance_bank.anchor"
        head_config.instance_bank.anchor = state[anchor_key].numpy()
        head_config.deformable_model.num_cams = num_cams
        head_config.deformable_model.use_deformable_func = False
    motion = model_config.head.motion_plan_head
    for name in ["motion_anchor", "plan_anchor"]:
        anchor_path = scratch / f"{name}.npy"
        np.save(anchor_path, state[f"head.motion_plan_head.{name}"].numpy())
        motion[name] = str(anchor_path)
    model = build_detector(model_config).cuda().eval()
    # Use the released config's inference precision, as in tools/test.py.
    if config.get("fp16") is not None:
        wrap_fp16_model(model)
    # Strict loading detects any accidental architecture or checkpoint mismatch.
    model.load_state_dict(state, strict=True)
    print(
        json.dumps(
            {
                "policy_loaded": True,
                "state_tensors": len(state),
                "attention": "PyTorch SDPA",
                "aggregation": "PyTorch grid_sample",
                "fp16_enabled": config.get("fp16") is not None,
                "camera_count": num_cams,
            }
        ),
        flush=True,
    )
    del checkpoint, state
    return model


def infer(model, packet, command):
    rgb = torch.from_numpy(packet["images"].copy()).cuda().float().permute(0, 3, 1, 2)
    mean = rgb.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = rgb.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    image = ((rgb - mean) / std)[None]
    pose = packet["world_from_lidar"]
    timestamp = float(packet["timestamp"])
    one_hot = encode_command(command)
    cmd = int(one_hot.argmax())
    command_tensor = torch.from_numpy(one_hot)[None].cuda()
    with torch.no_grad():
        output = model(
            image,
            timestamp=torch.tensor([timestamp], dtype=torch.float64, device="cuda"),
            projection_mat=torch.from_numpy(packet["projection_mat"])[None].cuda(),
            image_wh=torch.tensor([[[704, 256]] * len(rgb)], dtype=torch.float32, device="cuda"),
            gt_ego_fut_cmd=command_tensor,
            img_metas=[
                {"T_global": pose, "T_global_inv": np.linalg.inv(pose), "timestamp": timestamp}
            ],
        )[0]["img_bbox"]
    final_plan = output["final_planning"].numpy()
    candidates = output["planning"].numpy()[cmd]
    candidate_errors = np.abs(candidates - final_plan[None]).max(axis=(1, 2))
    selected_mode = int(candidate_errors.argmin())
    if candidate_errors[selected_mode] > 1e-5:
        raise RuntimeError("Decoded plan did not match the requested navigation branch.")
    output["navigation_audit"] = dict(
        command=command,
        one_hot=one_hot.tolist(),
        branch_index=cmd,
        selected_mode=selected_mode,
        selected_branch_max_abs_error=float(candidate_errors[selected_mode]),
    )
    return final_plan, output


class SparseDrive:
    rig = "sparse"
    warmup = 4

    def __init__(self, model, choose=None):
        self.model = model
        self.choose = choose

    @classmethod
    def load(cls, cfg):
        with TemporaryDirectory() as temp:
            return cls(build_policy(cfg, Path(temp)))

    def reset(self):
        head = self.model.head
        head.det_head.instance_bank.reset()
        head.map_head.instance_bank.reset()
        head.motion_plan_head.instance_queue.reset()

    def __call__(self, obs):
        plan, output = infer(self.model, obs.packet, "straight")
        if self.choose is not None and obs.active:
            plan = self.choose(output, obs)
        return sensor_trajectory_to_ego(plan, obs.packet["ego_from_lidar"])
