"""Local, self-contained controls with relative PNG paths (works on file://)."""

from pathlib import Path
import json
from PIL import Image


def write_viewer(out, record, meta, between):
    frames = []
    for i, row in enumerate(record["frames"]):
        idx = i // (between + 1)
        if "policy" in record:
            frames.append(
                [
                    row["seconds"],
                    None,
                    f"source_{idx:04d}.png",
                    row["frame"],
                    row["speed_mps"],
                    *row["delta_forward_left_m"],
                ]
            )
            continue
        source = Path(meta["files"][idx])
        ref = None
        if source.is_file():
            ref = f"source_{idx:04d}.png"
            if not (out / ref).exists():
                with Image.open(source) as orig:
                    orig.convert("RGB").resize(
                        tuple(meta["render_hw"][::-1]), Image.Resampling.BILINEAR
                    ).save(out / ref)
        frames.append([row["seconds"], row["mean_alpha"], ref, row["source_frame"]])
    template = (Path(__file__).parents[1] / "ui" / "forward.html").read_text(encoding="utf8")
    data = dict(
        check=record["backend"] == "lidar_renderer_check",
        frames=frames,
        right=record.get("right_m"),
        replay="policy" in record,
    )
    (out / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")), encoding="utf8"
    )
