"""Local classroom pipeline for a frontal, one-arm RPO motion."""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import pose_tracking

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
FPS = 50
MAX_SECONDS = 15


def load_pose(path):
    pose = json.loads(path.read_text())
    rows = pose["frames"]
    width, height = float(pose["width"]), float(pose["height"])
    if not (1 <= width <= 8192 and 1 <= height <= 8192 and 2 <= len(rows) <= 2000):
        raise ValueError("Expected a clip with at least two frames and valid dimensions.")
    times = np.array([row["time_s"] for row in rows], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Pose timestamps must be finite and strictly increasing.")
    if not 0.5 <= times[-1] - times[0] <= MAX_SECONDS + 0.01:
        raise ValueError("Use a clip between 0.5 and 15 seconds long.")
    return pose


def normalize_video(video, normalized):
    """Make an upright, constant-rate video for the pose trackers."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(video), "-an", "-sn",
         "-t", str(MAX_SECONDS), "-vf",
         "scale=720:720:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
         "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(normalized)],
        check=True, timeout=90, capture_output=True,
    )


def extract(video, output, normalized, tracker="mediapipe"):
    """Normalize the video and run the selected pose tracker."""
    if tracker not in ("mediapipe", "apple"):
        raise ValueError("Choose MediaPipe or Apple Vision.")
    if tracker == "apple" and not pose_tracking.apple_available():
        raise ValueError("Apple Vision requires macOS 14+ and Swift. Choose MediaPipe.")
    normalize_video(video, normalized)
    if tracker == "mediapipe":
        pose_tracking.track_mediapipe(normalized, output)
    else:
        subprocess.run(
            ["swift", str(ROOT / "extract_pose.swift"), str(normalized), str(output)],
            check=True, timeout=180, capture_output=True,
        )
        pose = load_pose(output)
        pose.update(tracker="apple", estimator="Apple Vision")
        output.write_text(json.dumps(pose), encoding="utf-8")
    load_pose(output)


def retarget(pose_path, output, side="right", smoothing=2.0):
    """Fit a single arm from image-plane directions and calculate named RPO state."""
    if side not in ("left", "right") or not 0 <= smoothing <= 8:
        raise ValueError("Choose left/right and a smoothing value between 0 and 8.")
    pose = load_pose(pose_path)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((ASSETS / "rpo.json").read_text())
    model = mj.MjModel.from_xml_path(str(ASSETS / "mjcf/rpo.xml"))
    data = mj.MjData(model)
    joints = config["joint_names"]
    rest = np.array(config["rest_rad"])
    limits = np.array(config["limits_rad"])
    addresses = np.array([model.joint(n).qposadr.item() for n in joints])
    data.qpos[addresses] = rest
    mj.mj_forward(model, data)

    foot_heights = []
    foot_ids = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in foot_ids and model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            foot_heights.append(world[:, 2].min())
    data.qpos[2] -= min(foot_heights)
    root = data.qpos[:7].copy()
    mj.mj_forward(model, data)

    shoulder = model.body(side + "_arm_roll_link").id
    elbow = model.body(side + "_elbow_pitch_link").id
    hand = model.body(side + "_elbow_yaw_link").id
    tip_local = np.array([0.11, 0, 0])

    def arm_points():
        tip = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ tip_local
        return np.array([data.xpos[shoulder], data.xpos[elbow], tip])

    lengths = np.linalg.norm(np.diff(arm_points(), axis=0), axis=1)
    rows = pose["frames"]
    source_times = np.array([row["time_s"] for row in rows])
    duration = float(source_times[-1] - source_times[0])
    time = np.arange(int(np.floor(duration * FPS + 1e-8)) + 1) / FPS
    keys = [side + "_" + name + "_joint" for name in ("shoulder_1", "forearm", "hand")]
    xy_conf = np.array([[row.get("image_xy_conf", {}).get(k, [0, 0, 0])
                         for k in keys] for row in rows], dtype=float)
    if xy_conf.shape != (len(rows), 3, 3) or not np.isfinite(xy_conf).all():
        raise ValueError("Expected finite [x, y, confidence] triples for shoulder, elbow and wrist.")
    pixels = np.empty((len(time), 3, 2))
    seen = {}
    gaps = {}
    for index, key in enumerate(keys):
        good = xy_conf[:, index, 2] >= 0.45
        valid_times = source_times[good]
        if len(valid_times) < 3 or valid_times[-1] - valid_times[0] < duration / 2:
            raise ValueError(f"{key} is missing or below confidence for too much of the clip.")
        seen[key] = int(good.sum())
        gaps[key] = float(np.diff(np.r_[source_times[0], valid_times, source_times[-1]]).max())
        curve = PchipInterpolator(valid_times, xy_conf[good, index, :2], axis=0)
        samples = curve(np.clip(time + source_times[0], valid_times[0], valid_times[-1]))
        samples *= [pose["width"], pose["height"]]
        pixels[:, index] = gaussian_filter1d(samples, smoothing, axis=0) if smoothing else samples

    delta = np.diff(pixels, axis=1)
    scale = np.percentile(np.linalg.norm(delta, axis=2), 98, axis=0)
    if np.any(scale <= 1):
        raise ValueError("Arm segments are too small in the image. Film closer with the arm visible.")
    yz = delta / scale[None, :, None] * [1, -1]
    yz /= np.maximum(np.linalg.norm(yz, axis=-1, keepdims=True) / 0.985, 1)
    forward = np.sqrt(1 - np.square(yz).sum(axis=-1))
    target = np.concatenate((forward[:, :, None], yz), axis=2) * lengths[None, :, None]
    active = np.array([joints.index(side + "_" + n + "_joint")
                       for n in ("arm_pitch", "arm_roll", "arm_yaw", "elbow_pitch")])
    low, high = limits[active].T
    low, high = low + 0.04, high - 0.04
    q = np.tile(rest, (len(time), 1))
    last = np.clip(rest[active], low, high)
    for i, goal in enumerate(target):
        def residual(angles):
            data.qpos[addresses[active]] = angles
            mj.mj_kinematics(model, data)
            error = np.diff(arm_points(), axis=0) - goal
            return np.r_[(error * [.28, 1, 1]).ravel(), 1.4 * error.sum(axis=0) * [.32, 1, 1],
                         .008 * (angles - rest[active]), .025 * (angles - last)]

        last = least_squares(residual, last, bounds=(low, high), max_nfev=55).x
        q[i, active] = last
    if smoothing:
        q = gaussian_filter1d(q, smoothing, axis=0, mode="nearest")
    report = dict(
        fps=FPS, time_s=time.tolist(), source_time_offset_s=float(source_times[0]),
        joint_names=joints, limits_rad=limits.tolist(), active_joints=[joints[i] for i in active],
        confidence_frames=seen, longest_interpolated_gap_s=gaps, side=side, smoothing=smoothing,
    )
    return save_motion(output, model, data, root, time, q, report)


def save_motion(output, model, data, root, time, q, report):
    """Regenerate joint velocities and link state from the current trajectory."""
    output.mkdir(parents=True, exist_ok=True)
    joints = report["joint_names"]
    limits = np.array(report["limits_rad"])
    if not np.isfinite(q).all() or np.any(q < limits[:, 0] - 1e-7) or np.any(q > limits[:, 1] + 1e-7):
        raise ValueError("A reference joint is outside the configured lab interval.")
    addresses = np.array([model.joint(n).qposadr.item() for n in joints])
    dofs = np.array([model.joint(n).dofadr.item() for n in joints])
    bodies = ["base_link"] + [name.removesuffix("_joint") + "_link" for name in joints]
    ids = np.array([model.body(name).id for name in bodies])
    hand = model.body(report.get("side", "right") + "_elbow_yaw_link").id
    moving_root = root.ndim == 2
    if moving_root:
        if root.shape != (len(time), 7) or not np.isfinite(root).all():
            raise ValueError("Expected one finite root pose per motion frame.")
        root_rot = Rotation.from_quat(root[:, 3:7], scalar_first=True)
        roots_linear = np.gradient(root[:, :3], 1 / FPS, axis=0)
        frames = np.arange(len(time))
        prev, next_ = np.maximum(frames - 1, 0), np.minimum(frames + 1, len(time) - 1)
        roots_angular = root_rot.inv().apply(
            (root_rot[next_] * root_rot[prev].inv()).as_rotvec() * (FPS / (next_ - prev))[:, None]
        )
    else:
        data.qpos[:7] = root
    dq = np.gradient(q, 1 / FPS, axis=0)
    pos, quat = np.empty((len(q), len(ids), 3)), np.empty((len(q), len(ids), 4))
    linear, angular = np.empty_like(pos), np.empty_like(pos)
    hand_pos = np.empty((len(q), 3))
    jac = np.empty((3, model.nv))
    rot = np.empty_like(jac)
    for i, angles in enumerate(q):
        if moving_root:
            data.qpos[:7] = root[i]
            data.qvel[:3] = roots_linear[i]
            data.qvel[3:6] = roots_angular[i]
        data.qpos[addresses] = angles
        data.qvel[dofs] = dq[i]
        mj.mj_forward(model, data)
        pos[i], quat[i] = data.xpos[ids], data.xquat[ids]
        hand_pos[i] = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ [0.11, 0, 0]
        for j, body in enumerate(ids):
            mj.mj_jacBody(model, data, jac, rot, body)
            linear[i, j], angular[i, j] = jac @ data.qvel, rot @ data.qvel
    for i in range(1, len(quat)):
        quat[i, (quat[i] * quat[i-1]).sum(axis=-1) < 0] *= -1
    fields = dict(joint_pos=q, joint_vel=dq, body_pos_w=pos, body_quat_w=quat,
                  body_lin_vel_w=linear, body_ang_vel_w=angular)
    if not all(np.isfinite(values).all() for values in fields.values()):
        raise ValueError("Robot trajectory contains non-finite values.")
    np.savez_compressed(
        output / "motion.npz", **{k: v.astype(np.float32) for k, v in fields.items()},
        fps=np.array([FPS], np.float32), joint_names=joints, body_names=bodies,
        quaternion_order="wxyz", time_s=time, root_qpos_wxyz=root,
    )
    report.update({key: value.tolist() for key, value in fields.items()})
    report.update(body_names=bodies, hand_pos_m=hand_pos.tolist(),
                  fields={key: list(value.shape) for key, value in fields.items()})
    (output / "motion.json").write_text(json.dumps(report, allow_nan=False))
    return report


def edit_motion(source, output, joint, start_s, end_s, degrees):
    """Add a smooth joint-angle offset within the selected frame interval."""
    report = json.loads((source / "motion.json").read_text())
    time = np.array(report["time_s"])
    if joint not in report["joint_names"]:
        raise ValueError("Choose a joint from the RPO graph selector.")
    if not 0 <= start_s < end_s <= time[-1] + 1e-8:
        raise ValueError("Choose a start and end within the motion, with start before end.")
    if not np.isfinite(degrees) or abs(degrees) > 90 or degrees == 0:
        raise ValueError("Enter a nonzero angle between −90° and +90°.")
    first = round(start_s * FPS)
    last = min(round(end_s * FPS), len(time) - 1)
    if last - first < 3:
        raise ValueError("Choose an interval of at least 0.06 s.")
    index = report["joint_names"].index(joint)
    q = np.array(report["joint_pos"])
    low, high = report["limits_rad"][index]
    # The endpoints remain identical to the source. The offset ramps in and out.
    window = np.sin(np.pi * np.arange(1, last - first) / (last - first)) ** 2
    window /= window.max()
    interior = q[first + 1:last, index]
    room = high - interior if degrees > 0 else interior - low
    bound = max(0, float(np.min(room / window)))
    if bound < 1e-8:
        raise ValueError("This joint has no room in that direction over the selected interval.")
    offset = np.copysign(min(abs(np.deg2rad(degrees)), bound), degrees)
    interior += offset * window
    report.setdefault("edits", []).append(dict(
        joint=joint, start_s=float(time[first]), end_s=float(time[last]),
        requested_deg=degrees, applied_deg=float(np.rad2deg(offset)),
    ))
    with np.load(source / "motion.npz", allow_pickle=False) as motion:
        root = motion["root_qpos_wxyz"]
    model = mj.MjModel.from_xml_path(str(ASSETS / "mjcf/rpo.xml"))
    return save_motion(output, model, mj.MjData(model), root, time, q, report)


def preview(npz_path, destination):
    """Render numeric qpos in MuJoCo using forward kinematics."""
    model = mj.MjModel.from_xml_path(str(ASSETS / "mjcf/rpo.xml"))
    with np.load(npz_path, allow_pickle=False) as motion:
        q = motion["joint_pos"]
        names = motion["joint_names"]
        root = motion["root_qpos_wxyz"]
    data = mj.MjData(model)
    if root.ndim == 1:
        data.qpos[:7] = root
    addresses = [model.joint(name).qposadr.item() for name in names.tolist()]
    camera = mj.MjvCamera()
    camera.lookat[:] = [0, 0, .62]
    camera.azimuth, camera.elevation, camera.distance = 165, -4, 2.2
    width, height = 480, 480
    encoder = imageio_ffmpeg.write_frames(
        str(destination), (width, height), fps=25, codec="libx264",
        output_params=["-movflags", "+faststart"],
    )
    with mj.Renderer(model, height=height, width=width) as renderer:
        try:
            encoder.send(None)
            for frame in range(0, len(q), 2):
                if root.ndim == 2:
                    data.qpos[:7] = root[frame]
                data.qpos[addresses] = q[frame]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera)
                encoder.send(renderer.render())
        finally:
            encoder.close()
    if not destination.is_file() or destination.stat().st_size < 1000:
        raise RuntimeError("MuJoCo preview was not encoded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    track = commands.add_parser("track")
    track.add_argument("video", type=Path)
    track.add_argument("output", type=Path)
    track.add_argument("--tracker", choices=("mediapipe", "apple"), default="mediapipe")
    fit = commands.add_parser("retarget")
    fit.add_argument("pose", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--side", choices=("left", "right"), default="right")
    fit.add_argument("--smoothing", type=float, default=2.0)
    render = commands.add_parser("preview")
    render.add_argument("motion", type=Path)
    render.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "track":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        extract(args.video, args.output, args.output.with_suffix(".preview.mp4"), args.tracker)
    elif args.command == "retarget":
        result = retarget(args.pose, args.output, args.side, args.smoothing)
        print(result["fields"])
    else:
        preview(args.motion, args.output)
