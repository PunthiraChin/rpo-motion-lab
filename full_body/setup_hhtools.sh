#!/bin/bash
# Install the optional pinned HHTools CPU solver for this lab.
set -euo pipefail

revision=93dd5cefd20b265a748f65aa504614790933d4dd
root="${RPO_HHTOOLS_ROOT:-$HOME/.cache/rpo-motion-lab/hhtools-${revision:0:7}}"

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "This setup is for a native Apple Silicon terminal."
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo "Install uv from https://docs.astral.sh/uv/getting-started/installation/ and rerun."
    exit 1
fi
if [ ! -e "$root" ]; then
    mkdir -p "$(dirname "$root")"
    git init -q "$root"
    git -C "$root" remote add origin https://github.com/Roboparty/human-humanoid-tools.git
fi
if ! git -C "$root" rev-parse --verify --quiet HEAD >/dev/null; then
    git -C "$root" fetch --depth 1 origin "$revision"
    git -C "$root" checkout --detach FETCH_HEAD
fi
if [ "$(git -C "$root" rev-parse HEAD)" != "$revision" ]; then
    echo "HHTools folder exists at a different revision. Choose another RPO_HHTOOLS_ROOT."
    exit 1
fi
(
    cd "$root"
    uv sync --locked --python 3.12 --no-dev
    uv run --no-sync python scripts/install_builtin_robots.py --only roboto_origin
)
