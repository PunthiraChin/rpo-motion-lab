"""Install the pinned RoboParty HHTools CPU solver on supported desktops."""

import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from full_body.run import HHTOOLS_REVISION, hhtools_dir


def install_source(root):
    if root.exists():
        marker = root / ".rpo-lab-revision"
        git_head = root / ".git/HEAD"
        if any(path.is_file() and path.read_text(encoding="utf-8").strip() == HHTOOLS_REVISION
               for path in (marker, git_head)):
            return
        raise ValueError("HHTools path exists at an unknown revision. Choose another RPO_HHTOOLS_ROOT.")
    root.parent.mkdir(parents=True, exist_ok=True)
    name = f"human-humanoid-tools-{HHTOOLS_REVISION}"
    url = f"https://codeload.github.com/Roboparty/human-humanoid-tools/zip/{HHTOOLS_REVISION}"
    print(f"Downloading HHTools {HHTOOLS_REVISION[:7]}…", flush=True)
    with tempfile.TemporaryDirectory(prefix="hhtools-download-", dir=root.parent) as scratch:
        scratch = Path(scratch)
        archive_path = scratch / "source.zip"
        with urllib.request.urlopen(url, timeout=120) as response, archive_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.namelist():
                parts = Path(member).parts
                if not parts or parts[0] != name or ".." in parts:
                    raise ValueError("Unexpected HHTools archive path.")
            archive.extractall(scratch)
        source = scratch / name
        (source / ".rpo-lab-revision").write_text(HHTOOLS_REVISION, encoding="utf-8")
        source.rename(root)


def main():
    system, machine = platform.system(), platform.machine().lower()
    if (system, machine) not in {("Windows", "amd64"), ("Windows", "x86_64"),
                                ("Linux", "x86_64"), ("Darwin", "arm64")}:
        raise ValueError("Full body needs Windows x64, Linux x64, or Apple Silicon macOS.")
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Install uv before running this setup.")
    root = hhtools_dir()
    install_source(root)
    env = {key: value for key, value in os.environ.items()
           if key not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    env["PYTHONIOENCODING"] = "utf-8"
    env["JAX_PLATFORMS"] = "cpu"
    subprocess.run([uv, "sync", "--locked", "--python", "3.12", "--no-dev"], cwd=root, env=env, check=True)
    subprocess.run([uv, "run", "--no-sync", "python", "scripts/install_builtin_robots.py", "--only", "roboto_origin"],
                   cwd=root, env=env, check=True)
    print("Full-body retargeting ready.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        raise SystemExit(f"HHTools setup failed: {error}")
