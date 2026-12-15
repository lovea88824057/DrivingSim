import json
import subprocess
from pathlib import Path

import numpy as np


class GaussianWorker:
    def __init__(self, args, scratch):
        self.log = (scratch / "renderer.log").open("w")
        command = [
            args.sg_python,
            "-u",
            str(Path(__file__).with_name("sg_worker.py")),
            "--sg-root",
            args.sg_root,
            "--config",
            args.sg_config,
            "--packet-dir",
            str(scratch / "packets"),
            "--lidar-forward",
            str(getattr(args, "lidar_forward", 0.0)),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        try:
            self.info = self.receive()
        except BaseException:
            self.close()
            raise

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            self.log.flush()
            tail = Path(self.log.name).read_text(errors="replace")[-2000:]
            raise RuntimeError(f"Renderer stopped. {self.log.name}\n{tail}")
        return json.loads(line)

    def actor_catalog(self):
        self.process.stdin.write('{"op":"actor_catalog"}\n')
        self.process.stdin.flush()
        return self.receive()

    def render(
        self,
        index,
        pose,
        tag,
        reference=False,
        include_original=False,
        lidar_forward=None,
        actor_overrides=None,
        camera_ids=None,
        exclude_actor_ids=None,
        full_front=False,
        training_view=False,
    ):
        request = {
            "index": index,
            "ego_pose": pose.tolist(),
            "tag": tag,
            "reference": reference,
            "include_original": include_original,
        }
        if training_view:
            if full_front:
                raise ValueError("Choose either the training camera or resized front")
            request["training_view"] = True
        if full_front:
            request["full_front"] = True
        if lidar_forward is not None:
            request["lidar_forward"] = float(lidar_forward)
        if actor_overrides is not None:
            request["actor_overrides"] = actor_overrides
        if camera_ids is not None:
            request["camera_ids"] = list(camera_ids)
        if exclude_actor_ids is not None:
            request["exclude_actor_ids"] = list(exclude_actor_ids)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        message = self.receive()
        with np.load(message["packet"]) as data:
            packet = {key: data[key] for key in data.files}
        return packet, message["render_seconds"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"op":"stop"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait(timeout=10)
        self.log.close()
