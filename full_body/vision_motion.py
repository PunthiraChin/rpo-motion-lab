"""Adapt the lab camera-space skeleton to the HHTools motion schema."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.io.npz import save_npz
from hhtools.retarget.calibration.reference import load_reference_pose

REFERENCE = "mocap_bvh"
FPS = 30
LANDMARKS = {
    "Hips": "root", "Spine": "spine", "Spine3": "centerShoulder",
    "Neck": "centerShoulder", "Head": "centerHead",
}
for side in ("Left", "Right"):
    LANDMARKS.update({
        side + bone: side.lower() + point
        for bone, point in (
            ("UpLeg", "Hip"), ("Leg", "Knee"), ("Foot", "Ankle"),
            ("Arm", "Shoulder"), ("ForeArm", "Elbow"), ("Hand", "Wrist"),
        )
    })


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths < 1e-5):
        raise ValueError("Vision reported coincident landmarks. Use a full-body clip.")
    return vectors / lengths


def body_axes(lateral, vertical):
    right = unit(lateral)
    up = unit(vertical - np.sum(vertical * right, axis=-1, keepdims=True) * right)
    return np.stack((right, np.cross(up, right), up), axis=-1)


def align_direction(before, after):
    """Shortest rotation between segment directions, with a stable antipodal axis."""
    before, after = unit(before), unit(after)
    dots = np.sum(before * after, axis=-1)
    quats = np.column_stack((np.cross(before, after), 1 + dots))
    opposite = dots < -0.99999
    if np.any(opposite):
        axis = np.eye(3)[np.abs(before[opposite]).argmin(axis=-1)]
        quats[opposite, :3] = unit(np.cross(before[opposite], axis))
        quats[opposite, 3] = 0
    return Rotation.from_quat(quats)


def make_motion(pose_path, human_height):
    pose = json.loads(pose_path.read_text(encoding="utf-8"))
    frames = pose["frames"]
    valid = [frame for frame in frames if frame.get("camera_xyz_m")]
    if len(frames) < FPS // 2 or len(valid) < 0.85 * len(frames):
        raise ValueError("The pose tracker must see the full body in at least 85% of the clip.")
    times = np.asarray([row["time_s"] for row in frames], dtype=float)
    known = np.asarray([row["time_s"] for row in valid], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Pose frame timestamps must be finite and strictly increasing.")
    if np.max(np.diff(np.r_[times[0], known, times[-1]])) > 0.25:
        raise ValueError("The pose tracker lost the body for over 0.25 s. Keep the feet and arms in frame.")
    reference = load_reference_pose(REFERENCE)
    names = list(reference.joint_names)
    index = {name: i for i, name in enumerate(names)}
    samples = np.asarray([
        [row["camera_xyz_m"][LANDMARKS[name]] for name in names] for row in valid
    ], dtype=float)
    # Vision camera coordinates are right, up, depth. Put the frontal
    # performer in the mocap frame (Z up, facing -Y).
    samples = samples[..., [0, 2, 1]] * [-1, 1, 1]
    time = times[0] + np.arange(int(round((times[-1] - times[0]) * FPS)) + 1) / FPS
    positions = PchipInterpolator(known, samples, axis=0)(np.clip(time, known[0], known[-1]))
    positions = gaussian_filter1d(positions, 1.25, axis=0, mode="nearest")

    def at(name):
        return positions[:, index[name]]

    def rest(name):
        return reference.positions[index[name]]

    initial = time <= time[0] + 0.35
    ankles = np.minimum(at("LeftFoot")[:, 2], at("RightFoot")[:, 2])
    head_height = np.asarray([row["camera_xyz_m"]["topHead"][1] for row in valid])
    first_height = np.median(head_height[known <= known[0] + 0.35]) - np.median(ankles[initial])
    if not 0.7 < first_height < 2.6:
        raise ValueError("Could not estimate body scale. Begin standing with your feet visible.")
    ground = np.median(ankles[initial]) - 0.07
    positions -= np.r_[np.median(at("Hips")[initial, :2], axis=0), ground]
    positions *= human_height / first_height

    # Vision does not give a distinct chest and neck point. Estimate chest
    # along the spine using the reference's chest-to-neck proportion.
    ratio = np.linalg.norm(rest("Spine3") - rest("Spine")) / np.linalg.norm(rest("Neck") - rest("Spine"))
    positions[:, index["Spine3"]] = at("Spine") + ratio * (at("Neck") - at("Spine"))

    baseline = Rotation.from_quat(reference.quaternions)
    delta = {}
    for bone, left, right in (("Hips", "LeftUpLeg", "RightUpLeg"),
                              ("Spine3", "LeftArm", "RightArm")):
        axes = body_axes(at(right) - at(left), at("Neck") - at("Hips"))
        rest_axes = body_axes(rest(right) - rest(left), rest("Neck") - rest("Hips"))
        delta[bone] = Rotation.from_matrix(axes @ rest_axes.T)

    lateral = at("RightUpLeg") - at("LeftUpLeg")
    lateral[:, 2] = 0
    rest_lateral = rest("RightUpLeg") - rest("LeftUpLeg")
    rest_lateral[2] = 0
    flat_heading = Rotation.from_matrix(
        body_axes(lateral, [0., 0., 1.]) @ body_axes(rest_lateral, [0., 0., 1.]).T
    )
    for side in ("Left", "Right"):
        for chain, start in ((("Arm", "ForeArm", "Hand"), "Spine3"),
                             (("UpLeg", "Leg", "Foot"), "Hips")):
            inherited = delta[start]
            for parent, child in zip(chain, chain[1:]):
                p, c = side + parent, side + child
                correction = align_direction(inherited.apply(rest(c) - rest(p)), at(c) - at(p))
                inherited = correction * inherited
                delta[p] = inherited
            delta[side + chain[-1]] = flat_heading if chain[-1] == "Foot" else inherited
    delta["Spine"] = delta["Hips"]
    delta["Neck"] = delta["Head"] = delta["Spine3"]
    quats = np.stack([(delta[name] * baseline[i]).as_quat() for i, name in enumerate(names)], axis=1)
    motion = Motion(
        name="vision-3d", hierarchy=Hierarchy.from_parent_names(names, reference.parent_names), positions=positions,
        quaternions=quats, framerate=FPS, source_format="npz",
        meta={"estimator": pose.get("estimator", "Apple Vision 3D"), "orientation_source": "estimated from landmarks",
              "reference_model": REFERENCE, "valid_frames": len(valid), "source_frames": len(frames)},
    )
    return motion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--human-height", type=float, default=1.70)
    args = parser.parse_args()
    if not 0.9 <= args.human_height <= 2.4:
        parser.error("--human-height must be in metres, between 0.9 and 2.4")
    motion = make_motion(args.pose, args.human_height)
    save_npz(motion, args.output)
    print(f"{motion.num_frames} frames at {motion.framerate} Hz, {motion.num_bones} HHTools landmarks")
