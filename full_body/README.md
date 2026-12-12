# Full-body retargeting

The same lab supports Windows x64, Linux x64 and Apple Silicon Mac. MediaPipe 3D + HHTools FRAX uses CPU, and Apple Vision remains an optional tracker on macOS 14+. Set up from the lab folder.

```sh
uv sync --locked
uv run --locked python setup_assets.py
uv run --locked python -m full_body.setup_hhtools
uv run --locked python serve.py
```

Open the printed URL. Upload a short upright video with a fixed, front-facing camera and the full person visible, including the feet. Begin standing. Choose **Full body (preview)** under **Retarget to RPO**, click **Retarget**, then render the MuJoCo preview. Inspect or edit the trajectory and download the 3D pose JSON and motion NPZ.

For a repeatable command-line run, choose an empty output folder.

```sh
uv run --locked python -m full_body.run my-wave.mov output/full-body --human-height 1.70
```

On macOS, add `--tracker apple` (requires Xcode Command Line Tools) to select the original Apple Vision 3D extractor.

The output folder includes the source motion JSON, HHTools human NPZ and robot CSV, lab motion NPZ/JSON and preview MP4. MediaPipe saves its original 33 landmarks and also a camera-space skeleton for HHTools. The adapter approximates root movement in the image plane, assumes a stationary camera, and estimates segment orientations. Depth and twists are approximate; the lab targets standing gestures. HHTools FRAX solves the whole-body trajectory with the RPO preset. MuJoCo calculates link state and shows kinematic playback. The full-body mode uses a separate pinned Python environment.

For training, review the reference, feet, joint limits, and the receiving loader's required joint/body order, WXYZ/XYZW convention and velocity definition.
