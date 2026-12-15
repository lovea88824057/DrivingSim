"""Log replay and scene edits. No planner or torch imports in this process."""

from dataclasses import dataclass, field
from itertools import combinations
import numpy as np
from .actors import ScriptedCar
from .session import SceneSession
from .traffic import boxes_overlap, vehicle_entity


@dataclass
class Edit:
    source_id: int
    track_id: int
    forward_m: float
    left_m: float = 0.0
    speed_mps: object = "ego"
    events: list = field(default_factory=list)

    def brake(self, start, acceleration, duration):
        self.events.append(
            dict(type="brake", start_s=start, acceleration_mps2=acceleration, duration_s=duration)
        )
        return self

    def change_lane(self, start, left, duration):
        self.events.append(
            dict(type="lane_change", start_s=start, target_left_m=left, duration_s=duration)
        )
        return self


class SceneEditor(SceneSession):
    """Each clip starts at cfg.start. Motion uses the logged road arc and real timestamps."""

    def __enter__(self):
        super().__enter__()
        self.assets = {v["track_id"]: v for v in self.catalog["actors"]}
        self.clear()
        self.coverage = {}
        centers = self.worker.info.get("front_centers", [])
        for tr, center in zip(self.catalog["tracks"], centers):
            for actor in tr["actors"]:
                vector = np.linalg.inv(actor["world_pose"]) @ np.r_[center, 1.0]
                self.coverage.setdefault(actor["track_id"], []).append(vector[:3])
        return self

    def clear(self):
        self.edits = {}
        self.removed = set()

    def _add(self, source_id, track_id, forward, left, speed):
        if source_id not in self.assets:
            raise ValueError(f"Unknown source track {source_id}")
        if track_id in self.edits or track_id in self.removed:
            raise ValueError(f"Duplicate edit for track {track_id}")
        if not isinstance(track_id, int) or track_id < 0:
            raise ValueError("Track IDs must be nonnegative integers")
        car = Edit(source_id, track_id, forward, left, speed)
        self.edits[track_id] = car
        return car

    def clone_agent(self, source_id, forward, left=0, speed="ego", track_id=None):
        if track_id is None:
            track_id = max([999, *self.assets, *self.edits]) + 1
        if track_id in self.assets:
            raise ValueError("Clone ID belongs to an existing actor")
        return self._add(source_id, track_id, forward, left, speed)

    def move_agent(self, track_id, forward, left=0, speed="ego"):
        return self._add(track_id, track_id, forward, left, speed)

    def remove_agent(self, track_id):
        if track_id not in self.assets or track_id in self.edits or track_id in self.removed:
            raise ValueError(f"Missing or edited track {track_id}")
        self.removed.add(track_id)

    def configure(self, edits):
        self.clear()
        for item in edits:
            spec = dict(item)
            op = spec.pop("op")
            events = spec.pop("events", [])
            if op == "remove" and not events:
                self.remove_agent(**spec)
            elif op in ("move", "clone"):
                fn = self.move_agent if op == "move" else self.clone_agent
                car = fn(**spec)
                car.events.extend(events)
            else:
                raise ValueError(f"Invalid operation {op}")

    def plan(self, index, ego_pose=None):
        start = self.cfg.start
        if not start <= index < len(self.times):
            raise ValueError("Outside recorded log")
        pose = self.poses[index] if ego_pose is None else np.asarray(ego_pose, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected finite world_from_ego matrix")
        np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        if np.linalg.det(pose[:3, :3]) < 0:
            raise ValueError("Reflected ego pose")

        def recorded(i):
            return {
                a["track_id"]: np.asarray(a["world_pose"])
                for a in self.catalog["tracks"][i]["actors"]
            }

        initial, actual = recorded(start), recorded(index)
        expected = {key: mat for key, mat in actual.items() if key not in self.removed}
        t = float(self.times[index] - self.times[start])
        overrides = []
        for key, edit in self.edits.items():
            source = edit.source_id
            if source not in initial or source not in actual:
                raise ValueError(f"Source {source} not reconstructed for frame {index}")
            cfg = dict(asset_track_id=key, spawn=vars(edit), events=edit.events)
            car = ScriptedCar(
                cfg,
                self.road,
                self.road.arc[start],
                self.speed_at(start),
                self.assets[source],
                initial[source],
                self.poses[start, 2, 3],
            )
            state = car.at(t)
            ov = state["override"]
            if source != key:
                ov["source_id"] = source
            overrides.append(ov)
            expected[key] = state["world_pose"]
        boxes = [vehicle_entity(-1, pose, 0, 4.08, 1.73, 1.5)]
        for key, mat in expected.items():
            meta = self.assets[self.edits[key].source_id if key in self.edits else key]
            boxes.append(vehicle_entity(key, mat, 0, meta["length"], meta["width"]))
        hits = [
            (a["track_id"], b["track_id"])
            for a, b in combinations(boxes, 2)
            if (a["track_id"] in self.edits or b["track_id"] in self.edits or a["track_id"] == -1)
            and boxes_overlap(a, b)
        ]
        if hits:
            raise ValueError(f"Frame {index}: overlapping boxes {hits}")
        return dict(index=index, t=t, pose=pose, expected=expected, overrides=overrides)

    def view_report(self, index, pose=None):
        """Geometric proxy only. A recorded projection can be occluded."""
        frame = self.plan(index, pose)
        if not self.coverage:
            return []
        cam = (
            frame["pose"]
            @ np.linalg.inv(self.poses[index])
            @ np.r_[self.worker.info["front_centers"][index], 1.0]
        )
        rows = []
        for track, edit in self.edits.items():
            xyz = (np.linalg.inv(frame["expected"][track]) @ cam)[:3]
            history = np.array(self.coverage[edit.source_id])
            distances = np.linalg.norm(history, axis=1)
            distance = float(np.linalg.norm(xyz))
            cosine = history @ xyz / np.maximum(1e-9, distances * distance)
            nearest = float(np.degrees(np.arccos(np.clip(cosine.max(), -1, 1))))
            rows.append(
                dict(
                    track_id=track,
                    source_id=edit.source_id,
                    nearest_angle_deg=nearest,
                    distance_m=distance,
                    minimum_logged_distance_m=float(distances.min()),
                    closer_than_log=bool(distance < distances.min() - 1e-4),
                )
            )
        return rows

    def render(self, index, cameras=(0,), ego_pose=None, original=False):
        plan = self.plan(index, ego_pose)
        if (
            not cameras
            or cameras[0] != 0
            or len(set(cameras)) != len(cameras)
            or not set(cameras) <= set(self.worker.info["camera_ids"])
        ):
            raise ValueError("Request front camera first, followed by optional unique side cameras")
        packet, _ = self.worker.render(
            index,
            plan["pose"],
            "scene",
            training_view=True,
            camera_ids=list(cameras),
            actor_overrides=plan["overrides"],
            exclude_actor_ids=sorted(self.removed),
            include_original=original,
        )
        ids = packet["actor_state_ids"].tolist()
        if sorted(ids) != sorted(plan["expected"]) or len(packet["painted_actor_ids"]):
            raise RuntimeError("Unexpected actor IDs or tint")
        for key, pose in zip(ids, packet["actor_state_poses"]):
            np.testing.assert_allclose(pose, plan["expected"][key], atol=2e-4, rtol=1e-5)
        return packet

    def export(self, output, frames=11, stride=1, cameras=(0,), **kwargs):
        from .generator import export_clip

        return export_clip(self, output, frames=frames, stride=stride, cameras=cameras, **kwargs)
