"""Single-user local 3DGS preview. Serial requests share one scene, no model imports."""

import argparse
import base64
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile

from PIL import Image

from .config import settings
from .editor import SceneEditor
from .generator import batch


def preview(editor, data):
    editor.configure(data["edits"])
    i = editor.cfg.start + int(data["offset"])
    packet = editor.render(i)
    buf = BytesIO()
    Image.fromarray(packet["images"][0]).save(buf, format="PNG", compress_level=1)
    return dict(image=base64.b64encode(buf.getvalue()).decode(), view=editor.view_report(i))


def launch(editor, port, output):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, obj):
            raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            template = (Path(__file__).parent / "ui/studio.html").read_text(encoding="utf8")
            ids = sorted(
                a["track_id"] for a in editor.catalog["tracks"][editor.cfg.start]["actors"]
            )
            raw = template.replace("/*IDS*/", json.dumps(ids)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            if self.path not in ("/preview", "/export"):
                return self.send_error(404)
            if self.headers.get("Origin") not in (
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            ):
                return self.send_error(403)
            if self.headers.get("Content-Type") != "application/json":
                return self.send_error(415)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if self.path == "/preview":
                    result = preview(editor, data)
                else:
                    dest = output / datetime.now().strftime("edit-%Y%m%d-%H%M%S-%f")
                    recipe = dict(
                        frames=31,
                        stride=1,
                        cameras=[0, 1, 2],
                        video=True,
                        variants=[dict(name="custom", edits=data["edits"])],
                    )
                    editor.configure(data["edits"])
                    for i in range(31):
                        editor.plan(editor.cfg.start + i)
                    batch(editor, recipe, dest)
                    result = dict(path=str((dest / "index.html").resolve()))
                self.reply(200, result)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                self.reply(400, dict(error=str(exc)))
            except (BrokenPipeError, ConnectionResetError):
                return

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="waymo002.json")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--port", type=int, default=18786)
    args = p.parse_args()
    try:
        with (
            tempfile.TemporaryDirectory() as work,
            SceneEditor(settings(args.config), work) as editor,
        ):
            launch(editor, args.port, args.out)
    except KeyboardInterrupt:
        pass
