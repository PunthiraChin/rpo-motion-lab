"""Fetch and verify the pinned robot and pose-estimator assets."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
MANIFEST = ASSETS / "rpo-asset-manifest.json"
COMMIT = "aa332a3c0a3c8a9d77e6df73c4c9698af0678b32"
ARCHIVE = f"https://codeload.github.com/Roboparty/rpo_description/zip/{COMMIT}"
POSE_MODEL = ASSETS / "models/pose_landmarker_full.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
POSE_MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def install_assets():
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = {
        relative_path: digest for relative_path, digest in expected.items()
        if not (ASSETS / relative_path).is_file()
        or sha256((ASSETS / relative_path).read_bytes()) != digest
    }
    if not missing:
        print(f"RPO assets ready ({len(expected)} verified files).")
        return

    print(f"Downloading pinned RPO model files from RoboParty ({COMMIT[:7]})…", flush=True)
    with tempfile.TemporaryDirectory(prefix="rpo-lab-assets-") as tmp:
        archive_path = Path(tmp) / "rpo.zip"
        with urllib.request.urlopen(ARCHIVE, timeout=45) as response, archive_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        with zipfile.ZipFile(archive_path) as archive:
            files = {}
            for relative_path, digest in missing.items():
                data = archive.read(f"rpo_description-{COMMIT}/{relative_path}")
                if sha256(data) != digest:
                    raise ValueError(f"Checksum mismatch for {relative_path}")
                files[relative_path] = data
        for relative_path, data in files.items():
            target = ASSETS / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"RPO assets ready ({len(expected)} verified files).")


def install_pose_model():
    if POSE_MODEL.is_file() and sha256(POSE_MODEL.read_bytes()) == POSE_MODEL_SHA256:
        print("MediaPipe pose model ready.")
        return
    print("Downloading Google MediaPipe pose model…", flush=True)
    with urllib.request.urlopen(POSE_MODEL_URL, timeout=60) as response:
        data = response.read()
    if sha256(data) != POSE_MODEL_SHA256:
        raise ValueError("MediaPipe pose model checksum mismatch.")
    POSE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    POSE_MODEL.write_bytes(data)
    print("MediaPipe pose model ready.")


if __name__ == "__main__":
    try:
        install_assets()
        install_pose_model()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Could not set up the lab assets. Check your internet connection and retry. Details: {exc}")
