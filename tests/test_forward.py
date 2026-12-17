"""CPU-only contract tests. No CUDA, checkpoints or StreetForward checkout required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from drivingsim import StreetForwardReplay
from drivingsim.forward import load_clip
from drivingsim.forward.backend import require_weights
from drivingsim.forward.diagnostic import lidar_scene
from drivingsim.forward.inputs import novel_pose, units_per_meter


class ForwardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.poses = np.tile(np.eye(4), (3, 1, 1))
        self.poses[:, 0, 3] = [0, 5, 10]

    def test_raw_front(self):
        for folder in ["images", "ego_pose", "extrinsics", "intrinsics"]:
            (self.root / folder).mkdir()
        (self.root / "timestamps.json").write_text(
            json.dumps({"FRONT": {"000005": 42, "000007": 42.2}})
        )
        np.savetxt(self.root / "intrinsics/0.txt", [8, 9, 7, 7])
        np.savetxt(self.root / "extrinsics/0.txt", self.poses[1])
        for i, pose in zip([5, 7], self.poses[1:]):
            Image.new("RGB", (14, 14)).save(self.root / f"images/{i:06d}_0.png")
            np.savetxt(self.root / f"ego_pose/{i:06d}_0.txt", pose)
        clip = load_clip(self.root, 5, 2, 2)
        self.assertEqual(clip.frames, [5, 7])
        np.testing.assert_allclose(clip.times, [0, 0.2])
        np.testing.assert_allclose(clip.cameras[:, 0, 3], [5, 10])
        self.assertEqual(clip.size, (14, 14))
        self.assertEqual(clip.K[0, 1, 1], 9)

    def test_edited_clip_and_log(self):
        (self.root / "log").mkdir()
        frames = []
        for i, pose in enumerate(self.poses):
            for root in (self.root, self.root / "log"):
                Image.new("RGB", (14, 14)).save(root / f"{i:04d}_0.png")
            frames.append(
                dict(
                    camera_times=[0, 10 + 0.5 * i],
                    source_frame=118 + i,
                    world_from_ego=pose.tolist(),
                    camera_from_world=[None, np.linalg.inv(pose).tolist()],
                    intrinsics=[None, np.eye(3).tolist()],
                )
            )
        path = self.root / "manifest.json"
        data = dict(frames=frames, cameras=[1, 0], image_wh=[14, 14])
        path.write_text(json.dumps(data))
        for log in [True, False]:
            clip = load_clip(self.root, 0, 2, 2, log)
            self.assertEqual(clip.paths[0].parent, self.root / "log" if log else self.root)
            self.assertEqual(clip.frames, [118, 120])
            np.testing.assert_allclose(clip.cameras, self.poses[::2])
            np.testing.assert_allclose(clip.times, [0, 1])
        with self.assertRaises(ValueError):
            load_clip(self.root, 1, 3, 1)
        frames[2]["camera_times"][1] = 9
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_clip(self.root, 0, 3, 1)

    def test_scale_and_camera_lever_arm(self):
        predicted = self.poses.copy()
        predicted[:, 0, 3] *= 0.2
        scale = units_per_meter(self.poses, predicted)
        self.assertAlmostEqual(scale, 0.2)
        cam = self.poses[0].copy()
        cam[0, 3] = 2
        ego = np.eye(4)
        ego[:2, :2] = [[0, -1], [1, 0]]
        moved = novel_pose(np.eye(4), cam, np.eye(4), ego, scale)
        np.testing.assert_allclose(moved[:3, 3], [-0.4, 0.4, 0])
        np.testing.assert_allclose(moved[:3, :3], ego[:3, :3])

    def test_invalid_pose_or_stationary(self):
        eye = np.eye(4)
        self.assertIsNone(units_per_meter(self.poses, np.tile(eye, (3, 1, 1))))
        with self.assertRaises(ValueError):
            novel_pose(eye, eye, eye, eye, None)
        with self.assertRaises(ValueError):
            novel_pose(eye, eye, eye, np.diag([1, -1, 1, 1]), 1)

    def test_no_silent_fallback_or_pickle(self):
        with self.assertRaisesRegex(FileNotFoundError, "model.safetensors"):
            require_weights(self.root)
        with self.assertRaisesRegex(ValueError, "trust-local-depth"):
            lidar_scene(None, 336, 504)

    def test_policy_feedback(self):
        calls = []

        def render(idx, pose):
            calls.append((idx, pose.copy()))
            return dict(images=np.zeros((1, 14, 14, 3), dtype=np.uint8))

        env = StreetForwardReplay(
            SimpleNamespace(
                poses=self.poses,
                times=np.array([0.0, 0.5, 1.0]),
                meta={"frames": [118, 123, 128]},
                render=render,
            )
        )
        plan = np.array([[5 * i, 0.5 * i] for i in range(1, 7)])
        with self.assertRaises(RuntimeError):
            env.step(plan)
        self.assertEqual(env.reset().frame, 118)
        with self.assertRaises(ValueError):
            env.step(plan[:4])
        obs, done = env.step(plan)
        self.assertFalse(done)
        self.assertEqual(obs.frame, 123)
        self.assertGreater(calls[-1][1][1, 3], 0)
        np.testing.assert_allclose(obs.packet["world_from_ego"], calls[-1][1])
        self.assertTrue(env.step(plan)[1])
        with self.assertRaises(RuntimeError):
            env.step(plan)
        env.reset()
        np.testing.assert_allclose(calls[-1][1], self.poses[0])
