"""MediaPipe 2D and 3D pose tracking for Windows, Linux and macOS.

The 2D landmark aliases retain the lab's original sample/IK schema. Raw
MediaPipe landmarks and the estimated camera-space skeleton are both saved.
"""

import json
import platform
import shutil
from pathlib import Path

import imageio_ffmpeg
import numpy as np

MODEL = Path(__file__).resolve().parent / "assets/models/pose_landmarker_full.task"
LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)
SIDES = {"left": (11, 13, 15, 23, 25, 27), "right": (12, 14, 16, 24, 26, 28)}
REQUIRED = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def apple_available():
    version = platform.mac_ver()[0]
    return bool(version and int(version.split(".")[0]) >= 14 and shutil.which("swift"))


def image_aliases(image, confidence):
    points = {}
    for side, indices in SIDES.items():
        for alias, index in zip(("shoulder_1", "forearm", "hand", "upLeg", "leg", "foot"), indices):
            points[f"{side}_{alias}_joint"] = [*image[index, :2], confidence[index]]
    for name, indices in (("root_joint", [23, 24]), ("neck_1_joint", [11, 12])):
        points[name] = [*image[indices, :2].mean(axis=0), confidence[indices].min()]
    return points


def camera_skeleton(world, root):
    """Adapt hip-centered 3D landmarks to the common upright camera convention."""
    # Rotate both Y and Z into the common upward, front-positive
    # camera convention. Flipping Y alone would reflect the skeleton.
    points = world * [1., -1., -1.] + root
    pelvis = points[[23, 24]].mean(axis=0)
    neck = points[[11, 12]].mean(axis=0)
    head = points[[7, 8]].mean(axis=0)
    neck_to_head = head - neck
    length = np.linalg.norm(neck_to_head)
    if length < 0.02:
        raise ValueError("Could not estimate the head orientation from the clip.")
    direction = neck_to_head / length
    result = {
        "root": pelvis, "spine": (pelvis + neck) / 2, "centerShoulder": neck,
        "centerHead": head, "topHead": head + direction * 0.10,
    }
    for side, indices in SIDES.items():
        for key, index in zip(("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle"), indices):
            result[side + key] = points[index]
    return {key: value.tolist() for key, value in result.items()}


def estimate_roots(detections, width, height):
    """Estimate small translations in the image plane with a fixed scale.

    MediaPipe world landmarks are hip-relative, so absolute depth is
    unavailable. This approximation is useful for a fixed-camera standing
    exercise; it holds camera depth constant.
    """
    first = [item for item in detections if item[0] <= 0.35]
    if not first:
        first = detections[:min(10, len(detections))]
    pairs = [(11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (24, 26)]
    scales = []
    initial_hips = []
    for _, image, world, confidence in first:
        pixels = image[:, :2] * [width, height]
        initial_hips.append(pixels[[23, 24]].mean(axis=0))
        for a, b in pairs:
            pixels_length = np.linalg.norm(pixels[a] - pixels[b])
            world_length = np.linalg.norm(world[a, :2] - world[b, :2])
            if min(confidence[a], confidence[b]) >= 0.45 and pixels_length >= 10 and world_length > 0.03:
                scales.append(world_length / pixels_length)
    if not scales:
        raise ValueError("Cannot estimate body scale. Record a standing pose with hips and shoulders visible.")
    origin = np.median(initial_hips, axis=0)
    metres_per_pixel = float(np.median(scales))
    if not np.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("Invalid camera scale.")
    return origin, metres_per_pixel


def track_mediapipe(video, destination):
    """Detect both image landmarks and world landmarks in one video pass."""
    import mediapipe as mp

    if not MODEL.is_file():
        raise ValueError("Pose model missing. Run: uv run --locked python setup_assets.py")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL), delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    frames = []
    detections = []
    reader = imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        width, height = metadata["size"]
        fps = float(metadata["fps"])
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for index, frame in enumerate(reader):
                timestamp = index / fps
                row = {"time_s": timestamp, "image_xy_conf": {}}
                frame_data = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_data),
                    round(timestamp * 1000),
                )
                if result.pose_landmarks and result.pose_world_landmarks:
                    image_points = result.pose_landmarks[0]
                    world_points = result.pose_world_landmarks[0]
                    image = np.array([[p.x, p.y, p.z] for p in image_points])
                    world = np.array([[p.x, p.y, p.z] for p in world_points])
                    confidence = np.array([
                        min(float(p.visibility), float(p.presence)) for p in image_points
                    ])
                    if np.isfinite(image).all() and np.isfinite(world).all() and np.isfinite(confidence).all():
                        row["image_xy_conf"] = image_aliases(image, confidence)
                        row["mediapipe_world_xyz_m"] = world.tolist()
                        row["mediapipe_image_xyz"] = image.tolist()
                        row["mediapipe_confidence"] = confidence.tolist()
                        if min(confidence[REQUIRED]) >= 0.40:
                            detections.append((timestamp, image, world, confidence))
                frames.append(row)
    finally:
        reader.close()

    if len(frames) < 15 or not any(row["image_xy_conf"] for row in frames):
        raise ValueError("No usable body pose found. Record at least half a second with the body visible.")
    if detections:
        try:
            origin, scale = estimate_roots(detections, width, height)
        except ValueError:
            detections = []
    if detections:
        by_time = {row["time_s"]: row for row in frames}
        for timestamp, image, world, _ in detections:
            centre = image[[23, 24], :2].mean(axis=0) * [width, height]
            shift = (centre - origin) * scale
            root = np.array([shift[0], -shift[1], 0.])
            try:
                by_time[timestamp]["camera_xyz_m"] = camera_skeleton(world, root)
            except ValueError:
                continue
    pose = {
        "tracker": "mediapipe", "estimator": "MediaPipe Pose Landmarker",
        "width": width, "height": height, "frames": frames,
        "mediapipe_landmark_names": LANDMARK_NAMES,
        "camera_xyz_m_note": "Estimated camera-plane translation; root depth held constant. Raw 3D is hip-relative.",
    }
    destination.write_text(json.dumps(pose, allow_nan=False), encoding="utf-8")
