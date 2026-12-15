import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from drivingsim import DrivingEnv, scenario, settings
from drivingsim.training import groups
from drivingsim.actors import verify_scenarios
from drivingsim.traffic import verify_simple_rules
from drivingsim.report import build, validate
from drivingsim.config import save
from drivingsim import score


class FakeWorker:
    def __init__(self, cfg, work):
        poses = np.tile(np.eye(4), (140, 1, 1))
        poses[:, 0, 3] = np.arange(140) * 1.5
        self.info = dict(iteration=30000, log_ego_poses=poses, timestamps=np.arange(140) * 0.1)
        self.closed = False
        self.calls = []

    def actor_catalog(self):
        pose = np.eye(4)
        pose[2, 3] = 1.0
        return dict(
            actors=[dict(track_id=6, length=4.3, width=2.0, height=1.8)],
            tracks=[dict(actors=[dict(track_id=6, world_pose=pose)])] * 140,
        )

    def render(self, i, pose, tag, **opts):
        self.calls.append((i, pose.copy()))
        ov = opts["actor_overrides"]
        return (
            dict(
                images=np.zeros((1, 384, 672, 3), dtype=np.uint8),
                actor_state_ids=[6] if ov else [],
                actor_state_poses=[ov[0]["world_pose"]] if ov else [],
            ),
            0.01,
        )

    def close(self):
        self.closed = True


class Straight:
    warmup = 0
    rig = "front"

    def reset(self):
        self.frames = []

    def __call__(self, obs):
        self.frames.append(obs.frame)
        return np.array([[7.5 * k, 0] for k in range(1, 7)])


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = SimpleNamespace(scene="test", iteration=30000, steps=8, start=20, seed=42)
        self.env = DrivingEnv(self.cfg, self.temp.name, FakeWorker)
        self.policy = Straight()

    def test_reuse_and_reset(self):
        with self.env as e:
            w = e.worker
            for case, stats in groups(e, self.policy, cases=[("lead_brake", 21)], size=2):
                self.assertEqual(stats[0], stats[1])
                self.assertEqual(len(w.calls), 18)
                self.assertEqual(len(self.policy.frames), 8)
                self.assertAlmostEqual(stats[0]["progress"], 60.0)
                np.testing.assert_allclose(w.calls[2][1], e.rows[2]["pose"])
            with self.assertRaises(RuntimeError):
                e.step(np.zeros((6, 2)))
        self.assertTrue(w.closed)

    def test_warmup_and_exploration(self):
        with self.env as e:
            self.policy.rig = "sparse"
            self.policy.warmup = 4
            calls = []

            def change(obs, plan):
                calls.append(obs.frame)
                plan[:, 1] = 1.0
                return plan

            r = e.rollout(self.policy, "cutin", steps=2, transform=change)
            self.assertEqual(self.policy.frames, [0, 5, 10, 15, 20, 25])
            self.assertEqual(calls, [20, 25])
            self.assertGreater(r.rows[-1]["ego_left"], 0.0)

    def test_follower(self):
        with self.env as e:
            rows = e.rollout(self.policy, "follower").rows
            self.assertEqual(rows[0]["agent_decisions"][0]["leader_id"], -1)
            self.assertLess(rows[1]["npc"]["speed"], rows[0]["npc"]["speed"])
            self.assertIsNone(rows[0]["ttc_s"])

    def test_validation(self):
        with self.env as e:
            e.reset("cutout")
            for bad in [np.zeros((5, 2)), np.zeros((6, 3)), np.full((6, 2), np.nan)]:
                with self.assertRaises(ValueError):
                    e.step(bad)
            with self.assertRaises(ValueError):
                e.reset("lead_cruise", steps=100)
            self.assertTrue(verify_scenarios()["passed"])
            self.assertTrue(verify_simple_rules()["passed"])

    def test_report_rejects_mismatch(self):
        with self.env as e:
            a = e.rollout(self.policy, "cutin")
            b = e.rollout(self.policy, "lead_brake")
            validate(vars(a), vars(a))
            with self.assertRaises(ValueError):
                validate(vars(a), vars(b))
            b = e.rollout(self.policy, "cutin")
            b.rows[1]["t"] += 0.1
            with self.assertRaises(AssertionError):
                validate(vars(a), vars(b))

    def test_offline_pair_and_mismatch(self):
        root = Path(self.temp.name)
        with self.env as e:
            for folder in ["base", "after"]:
                for name in ["sparsedrive", "simwam"]:
                    dest = root / folder / name
                    result = e.rollout(
                        self.policy, "lead_brake", output=dest / "lead_brake", steps=1
                    )
                    self.assertEqual(self.policy.frames, [20, 25])
                    save(dest / "metrics.json", {"lead_brake": result.metrics})
                    if folder == "after":
                        save(dest / "model.json", {"patch": name + ".pt"})
            build(root / "base", root / "after")
            html = (root / "base/comparison.html").read_text(encoding="utf8")
            self.assertEqual(html.count("data:image/jpeg;base64,"), 8)
            self.assertIn("simwam.pt", html)
            self.assertNotIn("/*DATA*/", html)
            from PIL import Image

            Image.new("RGB", (672, 384), "white").save(root / "after/simwam/lead_brake/20.png")
            with self.assertRaisesRegex(ValueError, "mismatched first view"):
                build(root / "base", root / "after")

    def test_initial_input_audit(self):
        with self.env as e:
            self.policy.rig = "sparse"
            self.policy.warmup = 4
            out = Path(self.temp.name) / "record"
            e.rollout(self.policy, "lead_brake", output=out, steps=1)
            a = json.loads((out / "episode.json").read_text())
            self.assertEqual([v["frame"] for v in a["initial_inputs"]], [0, 5, 10, 15, 20])
            b = json.loads((out / "episode.json").read_text())
            b["initial_inputs"][0]["images"] = "changed"
            with self.assertRaisesRegex(ValueError, "Initial policy inputs differ"):
                validate(a, b)

    def test_ttc_applicability(self):
        with self.env as e:
            ep = e.rollout(self.policy, "lead_cruise", steps=1)
            self.assertIsNone(ep.metrics["ttc"])
            for row in ep.rows:
                row["npc"]["speed"] = row["ego_speed"] - 0.02
            self.assertGreater(score(ep.rows)["ttc"], 99)

    def test_training_callbacks(self):
        visits = []
        with self.env as e:
            cases = [("cutin", 22), ("cutout", 24)]
            all_groups = list(
                groups(
                    e,
                    self.policy,
                    cases=cases,
                    size=2,
                    before_episode=visits.append,
                    reward=lambda rows: {"length": len(rows)},
                )
            )
            self.assertEqual(visits, [0, 1, 0, 1])
            self.assertEqual(all_groups[-1], (cases[-1], [{"length": 9}] * 2))
            with self.assertRaises(ValueError):
                next(groups(e, self.policy, size=1))

    def test_python_preserves_venv(self):
        cfg = Path(self.temp.name) / "test.json"
        cfg.write_text(json.dumps(dict(start=20, steps=8, sg_python="venv/bin/python")))
        self.assertEqual(settings(cfg).sg_python, str(cfg.parent / "venv/bin/python"))
        self.assertEqual(scenario("lead_brake", 21)["spawn"]["forward_m"], 21)


if __name__ == "__main__":
    unittest.main()
