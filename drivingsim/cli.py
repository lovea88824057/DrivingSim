import argparse
from pathlib import Path
import subprocess
import tempfile

from . import settings, DrivingEnv, CASES
from .config import save


def evaluate(cfg, planner, dest, cases, patch):
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    if planner == "sparsedrive":
        from .policies.sparsedrive import SparseDrive as Adapter
    else:
        from .policies.simwam import SimWAM as Adapter
    dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp, DrivingEnv(cfg, temp) as env:
        policy = Adapter.load(cfg)
        if patch:
            from .policies.patches import apply_patch

            apply_patch(policy, patch)
        save(
            dest / "model.json",
            dict(
                planner=planner,
                patch=patch.name if patch else None,
                weights=cfg.checkpoint if planner == "sparsedrive" else cfg.assets,
            ),
        )
        results = {}
        for name in cases:
            result = env.rollout(policy, name, output=dest / name)
            results[name] = result.metrics
            print(planner, name, result.metrics, flush=True)
            save(dest / "metrics.json", results)
        print("peak policy GiB", torch.cuda.max_memory_allocated() / 2**30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["generate", "compare", "sparsedrive", "simwam", "report"])
    p.add_argument("--config", type=Path, default=Path("waymo002.json"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    for name in ("sparsedrive", "simwam"):
        p.add_argument("--" + name + "-patch", type=Path)
    p.add_argument("--after", type=Path, help="Second run for before / after replay")
    p.add_argument("--recipe", type=Path)
    opt = p.parse_args()
    if len(set(opt.cases)) != len(opt.cases):
        p.error("Each scenario must be unique")
    root = opt.out.resolve()
    if opt.action == "report":
        from .report import build

        build(root, opt.after)
        return
    cfg = settings(opt.config)
    if opt.action == "generate":
        import json
        from .generator import generate

        if not opt.recipe:
            p.error("generate requires --recipe")
        generate(cfg, json.loads(opt.recipe.read_text(encoding="utf-8")), root)
        return
    if opt.action == "compare":
        root.mkdir(exist_ok=False, parents=True)
        for name in ("sparsedrive", "simwam"):
            patch = getattr(opt, name + "_patch")
            extra = ["--" + name + "-patch", str(patch.resolve())] if patch else []
            subprocess.run(
                [
                    getattr(cfg, name + "_python"),
                    "-u",
                    "-m",
                    "drivingsim",
                    name,
                    "--config",
                    str(opt.config.resolve()),
                    "--out",
                    str(root),
                    "--cases",
                    *opt.cases,
                    *extra,
                ],
                check=True,
            )
        from .report import build

        build(root, opt.after)
    else:
        evaluate(cfg, opt.action, root / opt.action, opt.cases, getattr(opt, opt.action + "_patch"))
