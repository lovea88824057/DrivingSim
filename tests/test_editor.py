import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from drivingsim import SceneEditor, CASES, scenario
from drivingsim.generator import expand, batch


class FakeScene:
    def __init__(self, cfg, work):
        poses = np.tile(np.eye(4), (80, 1, 1))
        poses[:, 0, 3] = np.arange(80)
        self.poses = poses
        self.info = dict(
            iteration=30000,
            camera_ids=[0, 1, 2],
            log_ego_poses=poses,
            timestamps=np.arange(80) * 0.1,
            front_centers=poses[:, :3, 3],
        )

    def original(self, i):
        pose = self.poses[i].copy()
        pose[:3, 3] += [20, 4, 1]
        return pose

    def actor_catalog(self):
        return dict(
            actors=[dict(track_id=4, length=4, width=2, height=2)],
            tracks=[
                dict(
                    index=i, source_frame=i, actors=[dict(track_id=4, world_pose=self.original(i))]
                )
                for i in range(80)
            ],
        )

    def render(self, index, pose, tag, **kw):
        states = {4: self.original(index)} if 4 not in kw["exclude_actor_ids"] else {}
        states.update((v["track_id"], v["world_pose"]) for v in kw["actor_overrides"])
        frames = np.zeros((len(kw["camera_ids"]), 10, 16, 3), dtype=np.uint8)
        return (
            dict(
                images=frames,
                original_images=frames,
                actor_state_ids=np.array(list(states), dtype=int),
                actor_state_poses=np.array(list(states.values())),
                painted_actor_ids=np.array([], dtype=int),
                timestamp=index * 0.1,
                intrinsics=[],
                camera_from_world=[],
                camera_times=[],
                projection_mat=[],
                world_from_lidar=pose,
            ),
            0.0,
        )

    def close(self):
        pass


class EditorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.editor = SceneEditor(
            SimpleNamespace(start=20, iteration=30000, scene="unit"), self.work, FakeScene
        )
        self.editor.__enter__()
        self.addCleanup(self.editor.close)

    def test_clone_and_clear(self):
        e = self.editor
        c = e.clone_agent(4, 18).brake(0, -2, 1)
        p = e.render(30)
        self.assertEqual(p["actor_state_ids"].tolist(), [4, c.track_id])
        np.testing.assert_allclose(p["actor_state_poses"][0], e.worker.original(30))
        self.assertAlmostEqual(p["actor_state_poses"][1][0, 3], 47)
        self.assertGreater(e.view_report(30)[0]["nearest_angle_deg"], 5)
        e.clear()
        self.assertEqual(e.render(30)["actor_state_ids"].tolist(), [4])

    def test_move_remove(self):
        e = self.editor
        e.move_agent(4, 18, left=3.5).change_lane(0, 0, 1)
        self.assertAlmostEqual(e.render(20)["actor_state_poses"][0, 1, 3], 3.5)
        self.assertAlmostEqual(e.render(30)["actor_state_poses"][0, 1, 3], 0.0)
        e.clear()
        e.remove_agent(4)
        self.assertEqual(len(e.render(30)["actor_state_ids"]), 0)

    def test_reject_overlap_and_duplicates(self):
        e = self.editor
        with self.assertRaises(ValueError):
            e.clone_agent(4, 17, track_id=4)
        e.clone_agent(4, 1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            e.render(20)
        with self.assertRaises(ValueError):
            e.plan(80)

    def test_export_and_grid(self):
        root = self.work / "data"
        spec = dict(
            frames=2,
            cameras=[0, 1],
            grids=[
                dict(
                    name="braking",
                    edit=dict(op="clone", source_id=4),
                    values=dict(forward=[1, 15], braking=[-1, -2]),
                )
            ],
        )
        self.assertEqual(len(expand(spec)), 4)
        info = batch(self.editor, spec, root)
        self.assertEqual(len(info["clips"]), 3)
        self.assertEqual(len(info["rejected"]), 2)
        self.assertEqual(len(list(root.rglob("*.png"))), 16)
        self.assertNotIn("/*DATA*/", (root / "index.html").read_text(encoding="utf8"))
        with self.assertRaises(FileExistsError):
            batch(self.editor, spec, root)

    def test_no_tint_and_view_filter(self):
        for name in CASES:
            self.assertNotIn("appearance", scenario(name))
        spec = dict(
            frames=1,
            max_view_gap_deg=2,
            variants=[dict(name="far", edits=[dict(op="move", track_id=4, forward=14)])],
        )
        info = batch(self.editor, spec, self.work / "strict")
        self.assertEqual(len(info["rejected"]), 1)

    def test_custom_ego(self):
        pose = self.editor.poses[20].copy()
        pose[1, 3] += 0.3
        pkt = self.editor.render(20, ego_pose=pose)
        np.testing.assert_allclose(pkt["world_from_lidar"], pose)
        np.testing.assert_allclose(pkt["actor_state_poses"][0], self.editor.worker.original(20))


if __name__ == "__main__":
    unittest.main()
