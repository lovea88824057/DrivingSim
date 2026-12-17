"""Single-view ego replay using the same plan convention as DrivingEnv."""

import numpy as np
from ..env import Observation
from ..geometry import advance_ego


class StreetForwardReplay:
    """One action per source frame. No actor intervention or collision labels."""

    def __init__(self, scene):
        self.scene = scene
        self.obs = None

    def reset(self):
        self.i = 0
        self.pose = self.scene.poses[0].copy()
        self.speed = float(
            np.linalg.norm(self.scene.poses[1, :3, 3] - self.pose[:3, 3])
            / (self.scene.times[1] - self.scene.times[0])
        )
        return self._observe(0.0, 0.0)

    def _observe(self, acc, lat):
        packet = self.scene.render(self.i, self.pose)
        packet["world_from_ego"] = self.pose.copy()
        self.obs = Observation(
            packet,
            [self.speed, 0.0, acc, lat, 0.0, 1.0, 0.0, 0.0],
            self.scene.meta["frames"][self.i],
            self.i + 1 < len(self.scene.times),
            float(self.scene.times[self.i]),
        )
        return self.obs

    def step(self, xy):
        if self.obs is None or not self.obs.active:
            raise RuntimeError("Call reset before stepping a new clip")
        plan = np.asarray(xy, dtype=float)
        if plan.ndim != 2 or plan.shape[1] != 2 or len(plan) < 6:
            raise ValueError("Expected at least six (forward, left) pairs")
        dt = float(self.scene.times[self.i + 1] - self.scene.times[self.i])
        if dt > 3.0:
            raise ValueError("Camera gap exceeds the 3 s plan horizon")
        action = np.stack([-plan[:6, 1], plan[:6, 0]], axis=1)
        prev, v = self.pose, self.speed
        self.pose, self.speed, _ = advance_ego(prev, v, action, dt)
        rotation = prev[:3, :3].T @ self.pose[:3, :3]
        lat = float((v + self.speed) * 0.5 * np.arctan2(rotation[1, 0], rotation[0, 0]) / dt)
        self.i += 1
        obs = self._observe((self.speed - v) / dt, lat)
        return obs, not obs.active
