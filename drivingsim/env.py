"""Planner-agnostic closed loop. Coordinates are vehicle forward/left in metres."""

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import time
import numpy as np
from .config import scenario, save
from .geometry import advance_ego
from .renderer import GaussianWorker
from .actors import ScriptedCar
from .traffic import RoadPath, VehicleState, simple_rule_step, vehicle_entity, boxes_overlap
from .rewards import score


@dataclass
class Observation:
    packet: dict
    proprio: list
    frame: int
    active: bool
    t: float

    def fingerprints(self):
        """Digests of observation inputs before model-specific preprocessing."""
        values = {"proprio": self.proprio}
        for key in ("images", "projection_mat", "world_from_lidar", "timestamp", "camera_ids"):
            if key in self.packet:
                values[key] = self.packet[key]
        out = {"frame": self.frame}
        for key, value in values.items():
            arr = np.ascontiguousarray(value)
            h = hashlib.sha256(f"{arr.dtype}:{arr.shape}".encode())
            h.update(arr.view(np.uint8))
            out[key] = h.hexdigest()
        return out


@dataclass
class Episode:
    rows: list
    metrics: dict
    config: dict


class DrivingEnv:
    """One renderer per context, many resets. The model stays in the caller's process."""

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

    def reset(self, case, rig="front", *, steps=None, warmup=None):
        """Use warmup(obs) only for policies with temporal caches."""
        if self.worker is None:
            raise RuntimeError("Use a DrivingEnv context manager")
        if rig not in ("sparse", "front"):
            raise ValueError("Unknown camera rig")
        self.rig = rig
        self.spec = scenario(case) if isinstance(case, str) else copy.deepcopy(case)
        self.i = start = self.cfg.start
        steps = self.cfg.steps if steps is None else steps
        self.last = start + 5 * steps
        if steps < 1 or self.last >= len(self.times):
            raise ValueError("Rollout outside recorded range")
        self.rows = []
        self.pose = self.poses[start].copy()
        self.speed = self.speed_at(start)
        self.acc = (self.speed - self.speed_at(start - 5)) / (
            self.times[start] - self.times[start - 5]
        )
        self.lat = 0.0
        self.track = self.spec["asset_track_id"]
        self.excluded = self.spec.get("exclude_actor_ids", [])
        if self.track in self.excluded:
            raise ValueError("Controlled actor is excluded")
        meta = next(a for a in self.catalog["actors"] if a["track_id"] == self.track)
        src = next(
            a for a in self.catalog["tracks"][start]["actors"] if a["track_id"] == self.track
        )
        self.car = c = ScriptedCar(
            self.spec,
            self.road,
            self.road.arc[start],
            self.speed,
            meta,
            np.asarray(src["world_pose"]),
            self.pose[2, 3],
        )
        self.follower = None
        if self.spec.get("reactive"):
            v = self.speed + 2.0
            self.follower = VehicleState(
                self.track, c.initial_distance, v, v, c.length, c.width, c.center_height
            )
        if warmup is not None:
            for j in range(start - 20, start, 5):
                # Do not extrapolate a rear actor beyond the reconstructed path.
                pkt, _ = self._render(
                    j, self.poses[j], None if self.follower else c.at(self._time(j))
                )
                warmup(
                    Observation(
                        pkt,
                        [
                            self.speed_at(j) if j >= 5 else self.speed_at(5),
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            0.0,
                            0.0,
                        ],
                        j,
                        False,
                        self._time(j),
                    )
                )
        return self._observe()

    def _time(self, i):
        return float(self.times[i] - self.times[self.cfg.start])

    def _render(self, i, pose, npc, front=False):
        full = front or self.rig == "front"
        return self.worker.render(
            i,
            pose,
            "obs",
            camera_ids=[0] if full else None,
            full_front=full,
            actor_overrides=[npc["override"]] if npc else [],
            exclude_actor_ids=self.excluded if npc else self.excluded + [self.track],
        )

    def _observe(self):
        t = self._time(self.i)
        v = self.follower
        if v:
            world = v.world_pose(self.road, self.car.tilt)
            override = dict(
                track_id=self.track,
                world_pose=world.tolist(),
                velocity_world=(v.speed * world[:3, 0]).tolist(),
                appearance=self.spec.get("appearance"),
            )
            self.npc = dict(
                distance=v.distance,
                speed=v.speed,
                left_m=0.0,
                mode="reactive",
                world_pose=world,
                override=override,
            )
        else:
            self.npc = self.car.at(t)
        pkt, render_s = self._render(self.i, self.pose, self.npc)
        actual = pkt["actor_state_poses"][list(pkt["actor_state_ids"]).index(self.track)]
        np.testing.assert_allclose(actual, self.npc["world_pose"], atol=2e-4, rtol=1e-5)
        s, left = self.road.project(self.pose[:2, 3])
        self.ego = vehicle_entity(-1, self.pose, self.speed, 4.08, 1.73, 1.5)
        target = vehicle_entity(
            self.track, actual, self.npc["speed"], self.car.length, self.car.width
        )
        self.rows.append(
            dict(
                t=t,
                frame=self.i,
                pose=self.pose,
                ego_speed=self.speed,
                ego_s=s,
                ego_left=left,
                npc=self.npc,
                length=self.car.length,
                render_s=render_s,
                overlap=[-1] if boxes_overlap(target, self.ego) else [],
            )
        )
        self.obs = Observation(
            pkt,
            [self.speed, 0.0, self.acc, self.lat, 0.0, 1.0, 0.0, 0.0],
            self.i,
            self.i < self.last,
            t,
        )
        return self.obs

    def step(self, xy):
        """Execute one interval. Returns the next observation and terminal flag."""
        if not self.obs.active:
            raise RuntimeError("Episode finished. Reset before stepping again")
        plan = self._plan(xy)
        # The bicycle tracker uses canonical right/forward coordinates at zero offset.
        action = np.stack([-plan[:6, 1], plan[:6, 0]], axis=1)
        dt = float(self.times[self.i + 5] - self.times[self.i])
        old_speed, old_pose = self.speed, self.pose
        self.pose, self.speed, ctrl = advance_ego(
            old_pose, old_speed, action, dt, return_trace=True
        )
        self.rows[-1]["control"] = ctrl
        self.acc = (self.speed - old_speed) / dt
        R = old_pose[:3, :3].T @ self.pose[:3, :3]
        self.lat = float((self.speed + old_speed) * 0.5 * np.arctan2(R[1, 0], R[0, 0]) / dt)
        if self.follower:
            prev = 0.0
            decisions = []
            for point in ctrl["substeps"]:
                self.follower, d = simple_rule_step(
                    self.follower, self.road, [self.ego], point["time_s"] - prev
                )
                prev = point["time_s"]
                decisions.append(d)
                self.ego = vehicle_entity(-1, point["pose"], point["speed_mps"], 4.08, 1.73, 1.5)
            self.rows[-1]["agent_decisions"] = decisions
        self.i += 5
        return self._observe(), self.i == self.last

    def _plan(self, xy):
        plan = np.asarray(xy, dtype=float)
        if plan.ndim != 2 or plan.shape[1] != 2 or len(plan) < 6 or not np.isfinite(plan).all():
            raise ValueError(
                "Expected at least six finite [forward, left] points at 0.5s intervals"
            )
        self.rows[-1]["vehicle_plan"] = plan.copy()
        return plan

    def rollout(self, policy, case, *, output=None, steps=None, reward=score, transform=None):
        """No image writes or terminal inference in training. transform(obs, plan) may sample actions."""
        if output is not None:
            from PIL import Image

            output = Path(output)
            output.mkdir(exist_ok=False, parents=True)
        policy.reset()
        initial_inputs = []

        def warmup(obs):
            if output is not None:
                initial_inputs.append(obs.fingerprints())
            return policy(obs)

        obs = self.reset(case, policy.rig, steps=steps, warmup=warmup if policy.warmup else None)
        if output is not None:
            initial_inputs.append(obs.fingerprints())
        while obs.active or output is not None:
            start = time.perf_counter()
            plan = policy(obs)
            self.rows[-1]["inference_s"] = time.perf_counter() - start
            if output is not None:
                # Same uncropped front calibration on both sides, at each policy's own pose.
                rgb = (
                    obs.packet
                    if policy.rig == "front"
                    else self._render(self.i, self.pose, self.npc, True)[0]
                )["images"][0]
                Image.fromarray(rgb).save(output / f"{obs.frame}.png")
                if not obs.active:
                    self._plan(plan)
                    break
            if transform is not None:
                plan = transform(obs, plan)
            obs, _ = self.step(plan)
        metrics = reward(self.rows)
        spec = dict(
            scene=self.cfg.scene,
            iteration=self.cfg.iteration,
            case=self.spec,
            start=self.cfg.start,
            steps=len(self.rows) - 1,
            seed=self.cfg.seed,
        )
        if output is not None:
            save(
                output / "episode.json",
                dict(
                    config=spec,
                    rows=self.rows,
                    metrics=metrics,
                    rig=policy.rig,
                    initial_inputs=initial_inputs,
                ),
            )
        return Episode(self.rows, metrics, spec)
