"""Validate and package paired rollouts as a single no-server replay."""

import base64
import csv
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .config import CASES, save


def validate(a, b):
    if a["config"] != b["config"]:
        raise ValueError("Scenario, scene, seed or time window differ")
    if a.get("rig") == b.get("rig") and a.get("initial_inputs") and b.get("initial_inputs"):
        if a["initial_inputs"] != b["initial_inputs"]:
            raise ValueError("Initial policy inputs differ for the same camera rig")
    spec = a["config"]
    for ep in [a, b]:
        rows = ep["rows"]
        if len(rows) != spec["steps"] + 1:
            raise ValueError("Incomplete episode")
        if not np.isclose(ep["metrics"]["mae"], np.mean([abs(r["ego_left"]) for r in rows])):
            raise ValueError("MAE inconsistent with trajectory")
        for j, r in enumerate(rows):
            if r["frame"] != spec["start"] + 5 * j or (j and r["t"] <= rows[j - 1]["t"]):
                raise ValueError("Invalid frame order")
            if j:
                last = rows[j - 1]["control"]["substeps"][-1]
                np.testing.assert_allclose(last["pose"], r["pose"], atol=1.0e-6)
                np.testing.assert_allclose(last["speed_mps"], r["ego_speed"], atol=1.0e-6)
    for j, (x, y) in enumerate(zip(a["rows"], b["rows"])):
        np.testing.assert_allclose(x["t"], y["t"], atol=1.0e-6)
        if not j:
            np.testing.assert_allclose(x["pose"], y["pose"], atol=1.0e-6)
            np.testing.assert_allclose(x["ego_speed"], y["ego_speed"])
        if not j or not spec["case"]["reactive"]:
            np.testing.assert_allclose(x["npc"]["world_pose"], y["npc"]["world_pose"], atol=1.0e-5)


def jpeg(path):
    buf = io.BytesIO()
    with Image.open(path) as im:
        if im.size != (672, 384):
            raise ValueError("Mismatched display camera")
        im.convert("RGB").save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def collect(root):
    root = Path(root)
    planners = ["sparsedrive", "simwam"]

    def read(f):
        return json.loads(f.read_text(encoding="utf-8"))

    keys = [set(read(root / p / "metrics.json")) for p in planners]
    if not keys[0] or keys[0] != keys[1] or not keys[0].issubset(CASES):
        raise ValueError("Expected the same completed cases for both planners")
    data = {}
    flat = []
    checks = {}
    for case in CASES:
        if case not in keys[0]:
            continue
        pair = [read(root / p / case / "episode.json") for p in planners]
        validate(*pair)
        item = data[case] = dict(spec=pair[0]["config"], models=[])
        initial = []
        for planner, ep in zip(planners, pair):
            rows = ep["rows"]
            meta = root / planner / "model.json"
            model = dict(
                metrics=ep["metrics"],
                frames=[],
                patch=read(meta)["patch"] if meta.exists() else None,
            )
            item["models"].append(model)
            for k, r in enumerate(rows):
                path = root / planner / case / f"{r['frame']}.png"
                if k == 0:
                    initial.append(np.asarray(Image.open(path), dtype=float))
                n = r["npc"]
                mode = r.get("agent_decisions", [{}])[0].get("mode", n["mode"])
                if mode == "reactive" and k:
                    mode = rows[k - 1]["agent_decisions"][-1]["mode"]
                rel = n["distance"] - r["ego_s"]
                gap = r["gap_m"] if rel >= 0 else -rel + 1.5 - 2.04 - r["length"] / 2
                step = dict(
                    t=r["t"],
                    frame=r["frame"],
                    v=r["ego_speed"],
                    left=r["ego_left"],
                    s=r["ego_s"] - rows[0]["ego_s"],
                    gap=gap,
                    ttc=r["ttc_s"],
                    rel=rel,
                    nv=n["speed"],
                    nl=n["left_m"],
                    mode=mode,
                    hit=-1 in r["overlap"],
                    ms=r["inference_s"] * 1000,
                )
                flat.append(dict(planner=planner, case=case, **step))
                step.update(img=jpeg(path), plan=r["vehicle_plan"])
                model["frames"].append(step)
        error = np.abs(initial[0] - initial[1]).mean()
        if error > 1:
            raise ValueError(f"{case}: mismatched first view {error}")
        checks[case] = dict(frames=len(pair[0]["rows"]), first_rgb_mae=float(error))
    save(root / "audit.json", checks)
    with (root / "timeline.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(root, checks)
    return data


def build(root, after=None):
    root = Path(root)
    data = collect(root)
    if after:
        after = Path(after).resolve()
        other = collect(after)
        if data.keys() != other.keys():
            raise ValueError("Expected matching cases in both runs")
        comparisons = {}
        for k in data:
            comparisons[k] = {}
            for name in ("sparsedrive", "simwam"):
                pair = [
                    json.loads((d / name / k / "episode.json").read_text(encoding="utf-8"))
                    for d in [root, after]
                ]
                validate(*pair)
                a, b = [
                    np.asarray(
                        Image.open(d / name / k / f"{pair[0]['config']['start']}.png"), dtype=float
                    )
                    for d in [root, after]
                ]
                initial_error = float(np.abs(a - b).mean())
                first_plans = [np.asarray(ep["rows"][0]["vehicle_plan"]) for ep in pair]
                comparisons[k][name] = dict(
                    first_rgb_mae=initial_error,
                    input_hashes_verified=all(bool(ep.get("initial_inputs")) for ep in pair),
                    first_plan_max_delta_m=float(np.abs(first_plans[0] - first_plans[1]).max()),
                    mae_delta_m=pair[1]["metrics"]["mae"] - pair[0]["metrics"]["mae"],
                )
                if initial_error > 1:
                    raise ValueError("Different first-view images across runs")
            data[k]["models"].extend(other[k]["models"])
        save(root / "comparison_audit.json", comparisons)
    ui = Path(__file__).parent / "ui"
    html = (ui / "index.html").read_text(encoding="utf8")
    for slot, file in [("/*CSS*/", "style.css"), ("/*JS*/", "app.js")]:
        html = html.replace(slot, (ui / file).read_text(encoding="utf8"))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    target = root / ("comparison.html" if after else "index.html")
    target.write_text(html.replace("/*DATA*/", payload), encoding="utf-8")
    print(target)
