import json
from pathlib import Path
from types import SimpleNamespace

TRAIN = [("lead_brake", 21), ("cutin", 23), ("cutout", 27), ("lead_brake", 25)]
CASES = dict(lead_brake=24, cutin=26, cutout=22, lead_cruise=28, follower=-15)


def settings(file):
    path = Path(file).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for k in (
        "sg_root",
        "sg_python",
        "sparsedrive_root",
        "checkpoint",
        "simwam_root",
        "assets",
        "sparsedrive_python",
        "simwam_python",
    ):
        if k in cfg:
            cfg[k] = str((path.parent / Path(cfg[k]).expanduser()).absolute())
    if cfg["steps"] < 1 or cfg["start"] < 20:
        raise ValueError("Need four history samples and at least one control step")
    return SimpleNamespace(**cfg)


def scenario(name, distance=None):
    if name not in CASES:
        raise KeyError(name)
    asset = "lead_cruise" if name == "follower" else name
    cfg = json.loads((Path(__file__).parent / "scenarios" / f"{asset}.json").read_text())
    cfg["spawn"]["forward_m"] = CASES[name] if distance is None else distance
    cfg["reactive"] = name == "follower"
    cfg["name"] = name
    return cfg


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, default=lambda obj: obj.tolist(), indent=2
        ),
        encoding="utf-8",
    )
    tmp.replace(path)
