#!/bin/bash
# Compatibility command for the original lab instructions.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --locked python -m full_body.setup_hhtools
