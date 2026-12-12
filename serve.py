"""Serve the classroom lab on this computer."""
import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pipeline
import pose_tracking
from full_body import run as full_body

ROOT = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/wave-preview.jpg": ("wave-preview.jpg", "image/jpeg"),
    "/humanoice-logo.png": ("humanoice-logo.png", "image/png"),
    "/fonts/unbounded.woff2": ("fonts/unbounded.woff2", "font/woff2"),
    "/fonts/prompt-regular.woff2": ("fonts/prompt-regular.woff2", "font/woff2"),
    "/fonts/prompt-semibold.woff2": ("fonts/prompt-semibold.woff2", "font/woff2"),
}
FILES = {
    "pose.json": "application/json",
    "pose3d.json": "application/json",
    "source.mp4": "video/mp4",
    "motion.json": "application/json",
    "motion.npz": "application/octet-stream",
    "preview.mp4": "video/mp4",
}


class LabHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def reply_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def send_file(self, file, content_type):
        if not file.is_file():
            self.send_error(404)
            return
        size = file.stat().st_size
        start, end, status = 0, size - 1, 200
        header = self.headers.get("Range")
        if header and content_type == "video/mp4":
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
            if not match or int(match[1]) >= size or (match[2] and int(match[2]) < int(match[1])):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            start = int(match[1])
            end = min(end, int(match[2])) if match[2] else end
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        if content_type == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with file.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = handle.read(min(remaining, 64 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self):
        if not self.valid_host():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path in STATIC:
            name, kind = STATIC[path]
            self.send_file(ROOT / "web" / name, kind)
        elif path == "/api/info":
            self.reply_json({"video_tracking": True, "apple_tracking": pose_tracking.apple_available(),
                             "full_body_tracking": full_body.available()})
        else:
            match = re.fullmatch(r"/runs/([a-f0-9]{32})/([a-z0-9.]+)", path)
            if match and match[2] in FILES:
                self.send_file(self.server.runs / match[1] / match[2], FILES[match[2]])
            else:
                self.send_error(404)

    def read_body(self, maximum):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= maximum:
            raise ValueError(f"File limit is {maximum // 1024 // 1024} MiB for this step.")
        return self.rfile.read(size)

    def new_run(self):
        name = secrets.token_hex(16)
        folder = self.server.runs / name
        folder.mkdir()
        return name, folder

    def existing_run(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-f0-9]{32}", name):
            raise ValueError("Load a sample or run pose tracking first.")
        return self.server.runs / name

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.valid_host() or origin != f"http://127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        folder = None
        try:
            path = urlsplit(self.path).path
            if path in ("/api/sample", "/api/video"):
                name, folder = self.new_run()
                pose = folder / "pose.json"
                if path == "/api/sample":
                    shutil.copyfile(ROOT / "examples/wave-pose.json", pose)
                else:
                    video = folder / "input.video"
                    try:
                        video.write_bytes(self.read_body(64 * 1024 * 1024))
                        tracker = parse_qs(urlsplit(self.path).query).get("tracker", ["mediapipe"])[0]
                        pipeline.extract(video, pose, folder / "source.mp4", tracker)
                    finally:
                        video.unlink(missing_ok=True)
                pipeline.load_pose(pose)
                self.reply_json({"run": name, "pose": f"/runs/{name}/pose.json",
                                 "video": f"/runs/{name}/source.mp4" if path == "/api/video" else None})
            elif path == "/api/retarget":
                args = json.loads(self.read_body(4096))
                source = self.existing_run(args["run"])
                name, folder = self.new_run()
                result = {"run": name, "motion": f"/runs/{name}/motion.json",
                          "npz": f"/runs/{name}/motion.npz"}
                if args["side"] == "full":
                    video = source / "source.mp4"
                    if not video.is_file():
                        raise ValueError("Upload a video to use the full-body retargeter.")
                    pose_file = source / "pose.json"
                    tracker = pipeline.load_pose(pose_file).get("tracker", "apple")
                    full_body.fit_normalized(video, folder, tracker=tracker, pose_path=pose_file)
                    result["pose3d"] = f"/runs/{name}/pose3d.json"
                else:
                    pipeline.retarget(source / "pose.json", folder, args["side"], float(args["smoothing"]))
                self.reply_json(result)
            elif path == "/api/edit":
                args = json.loads(self.read_body(4096))
                source = self.existing_run(args["run"])
                name, folder = self.new_run()
                pipeline.edit_motion(source, folder, args["joint"], float(args["start_s"]),
                                     float(args["end_s"]), float(args["degrees"]))
                self.reply_json({"run": name, "motion": f"/runs/{name}/motion.json",
                                 "npz": f"/runs/{name}/motion.npz"})
            elif path == "/api/preview":
                args = json.loads(self.read_body(4096))
                run = self.existing_run(args["run"])
                destination = run / "preview.mp4"
                destination.unlink(missing_ok=True)
                pipeline.preview(run / "motion.npz", destination)
                self.reply_json({"video": f"/runs/{run.name}/preview.mp4"})
            else:
                self.send_error(404)
        except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)
            if isinstance(error, subprocess.CalledProcessError):
                detail = (error.stderr or b"").decode(errors="replace").strip().splitlines()
                message = "Could not process the video. Use a short MP4 or MOV and check the terminal."
                print("\n".join(detail), file=sys.stderr)
            else:
                message = str(error)
            self.reply_json({"error": message}, status=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rpo-motion-lab-") as runs:
        with HTTPServer(("127.0.0.1", args.port), LabHandler) as server:
            server.runs = Path(runs)
            print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
