"""Lazy bridge to SimWAM. No SparseDrive or OpenMMLab dependency."""

from pathlib import Path
import importlib.util


class SimWAM:
    rig = "front"
    warmup = 0

    def __init__(self, model, predict, context):
        self.model = model
        self.predict = predict
        self.context = context

    @classmethod
    def load(cls, cfg):
        import torch

        if cfg.seed != 42:
            raise ValueError("Local SimWAM waymo_policy.py fixes the inference seed at 42")
        source = Path(cfg.simwam_root) / "wsl/waymo_policy.py"
        spec = importlib.util.spec_from_file_location("drivingsim_waymo_policy", source)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        base = Path(cfg.assets)
        ctx = torch.load(base / "umt5/context.pt", weights_only=True)["context"].cuda()
        model = api.load(base / "simwam_int8", cfg.gpu_gb)
        return cls(model, api.predict, ctx)

    def reset(self):
        pass

    def __call__(self, obs):
        xyh = self.predict(self.model, obs.packet["images"][0], obs.proprio, self.context)
        return xyh[:, :2]
