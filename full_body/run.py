"""Retarget a local video through MediaPipe or Apple Vision 3D and HHTools."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import pipeline
import pose_tracking

HERE = Path(__file__).resolve().parent
HHTOOLS_REVISION = "93dd5cefd20b265a748f65aa504614790933d4dd"
DEFAULT_HHTOOLS = Path.home() / ".cache" / "rpo-motion-lab" / f"hhtools-{HHTOOLS_REVISION[:7]}"
CALIBRATION = "mocap_bvh"


def hhtools_dir():
    return Path(os.environ.get("RPO_HHTOOLS_ROOT", DEFAULT_HHTOOLS)).expanduser().resolve()


def hhtools_executables():
    directory = hhtools_dir() / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    return directory / ("python" + suffix), directory / ("hhtools" + suffix)


def available():
    python, cli = hhtools_executables()
    return python.is_file() and cli.is_file()


def execute(command, step, timeout, env=None):
    result = subprocess.run(command, env={**(env or os.environ), "PYTHONIOENCODING": "utf-8"},
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(f"{step} failed. " + " ".join(lines[-4:]))
    return result.stdout


def load_robot_csv(csv_path, names):
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        root_columns = ["root_x", "root_y", "root_z", "root_qx", "root_qy", "root_qz", "root_qw"]
        joint_columns = [f"dof_{name}" for name in names]
        actual = [field for field in (reader.fieldnames or []) if field.startswith("dof_")]
        if set(actual) != set(joint_columns) or len(actual) != len(names):
            raise ValueError("HHTools export joint names differ from the lab's RPO model.")
        values = np.array([[float(row[key]) for key in ["time", *root_columns, *joint_columns]]
                           for row in reader], dtype=float)
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("HHTools export must have finite data and increasing time.")
    timestamps = values[:, 0] - values[0, 0]
    time = np.arange(int(np.floor((timestamps[-1] + 1e-6) * pipeline.FPS)) + 1) / pipeline.FPS
    samples = np.minimum(time, timestamps[-1])
    position = np.column_stack([np.interp(samples, timestamps, values[:, j]) for j in (1, 2, 3)])
    rotation = Slerp(timestamps, Rotation.from_quat(values[:, 4:8]))(samples)
    # Express playback in the same initial heading/frame as the one-arm lab.
    forward = rotation[0].apply([1, 0, 0])
    yaw = np.arctan2(forward[1], forward[0])
    align = Rotation.from_rotvec([0, 0, -yaw])
    position[:, :2] -= position[0, :2].copy()
    root = np.column_stack((align.apply(position), (align * rotation).as_quat(scalar_first=True)))
    q = np.column_stack([np.interp(samples, timestamps, column) for column in values[:, 8:].T])
    return time, root, q


def fit_normalized(video, output, human_height=1.70, tracker="mediapipe", pose_path=None):
    if not available():
        raise RuntimeError("Full-body retargeting needs the HHTools setup (see full_body/README.md).")
    if tracker not in ("mediapipe", "apple"):
        raise ValueError("Choose MediaPipe or Apple Vision.")
    if not 0.9 <= human_height <= 2.4:
        raise ValueError("Human height must be between 0.9 and 2.4 metres.")
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "pose3d.json"
    human = output / "human-motion.npz"
    robot = output / "robot-trajectory.csv"
    if tracker == "apple":
        if not pose_tracking.apple_available():
            raise ValueError("Apple Vision requires macOS 14+ and Swift.")
        execute(["swift", str(HERE / "extract_pose_3d.swift"), str(video), str(raw)],
                "Apple Vision 3D", 180)
    elif pose_path:
        shutil.copyfile(pose_path, raw)
    else:
        pose_tracking.track_mediapipe(video, raw)
    hhtools_python, hhtools_cli = hhtools_executables()
    height = str(human_height)
    execute([str(hhtools_python), str(HERE / "vision_motion.py"), str(raw), str(human),
             "--human-height", height], "Vision-to-HHTools conversion", 60)
    hhtools_log = execute(
        [str(hhtools_cli), "retarget", "run", str(human),
         "--robot", "roboto_origin", "--backend", "frax", "--calibration-reference",
         CALIBRATION, "--human-height", height, "-o", str(robot)],
        "HHTools RPO retargeting", 240, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    (output / "hhtools.log").write_text(hhtools_log)
    cfg = json.loads((pipeline.ASSETS / "rpo.json").read_text())
    names = cfg["joint_names"]
    time, root, q = load_robot_csv(robot, names)
    model = mj.MjModel.from_xml_path(str(pipeline.ASSETS / "mjcf/rpo.xml"))
    report = dict(
        fps=pipeline.FPS, time_s=time.tolist(), joint_names=names,
        limits_rad=cfg["limits_rad"], active_joints=names,
        method=("Apple Vision 3D" if tracker == "apple" else "MediaPipe 3D") + " + HHTools FRAX",
        human_height_m=human_height,
        source_time_offset_s=0.0,
    )
    return pipeline.save_motion(output, model, mj.MjData(model), root, time, q, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--human-height", type=float, default=1.70)
    parser.add_argument("--tracker", choices=("mediapipe", "apple"), default="mediapipe")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    video = args.output / "source.mp4"
    if args.video.resolve() == video.resolve():
        parser.error("Choose an output folder that does not contain the input as source.mp4.")
    pipeline.normalize_video(args.video, video)
    result = fit_normalized(video, args.output, args.human_height, args.tracker)
    pipeline.preview(args.output / "motion.npz", args.output / "preview.mp4")
    print(f"{len(result['time_s'])} frames, 23 RPO joints; wrote motion.npz and preview.mp4 to {args.output}")
