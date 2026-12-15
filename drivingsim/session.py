"""Shared lifetime of one Street Gaussians process and its log."""

from pathlib import Path
import numpy as np
from .renderer import GaussianWorker
from .traffic import RoadPath


class SceneSession:
    def __init__(self, cfg, work, renderer=GaussianWorker):
        self.cfg = cfg
        self.work = Path(work).resolve()
        self.renderer = renderer
        self.worker = None

    def __enter__(self):
        self.work.mkdir(exist_ok=True, parents=True)
        self.worker = self.renderer(self.cfg, self.work)
        try:
            info = self.worker.info
            if info["iteration"] != self.cfg.iteration:
                raise ValueError(f"Unexpected 3DGS iteration {info['iteration']}")
            self.poses = np.asarray(info["log_ego_poses"])
            self.times = np.asarray(info["timestamps"])
            self.road = RoadPath(self.poses[:, :3, 3])
            self.catalog = self.worker.actor_catalog()
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def __exit__(self, *exc):
        self.close()

    def speed_at(self, i):
        return float(
            np.linalg.norm(self.poses[i, :2, 3] - self.poses[i - 5, :2, 3])
            / (self.times[i] - self.times[i - 5])
        )
