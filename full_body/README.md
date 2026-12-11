# Full-body retargeting on Apple Silicon

Use an Apple Silicon Mac with macOS 14 or later, Xcode Command Line Tools, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run these commands from the lab folder.

```bash
uv sync --locked
uv run --locked python setup_assets.py
bash full_body/setup_hhtools.sh
uv run --locked python serve.py --port 8021
```

Open [RPO Motion Lab](http://127.0.0.1:8021/). Upload a short upright video with a stationary camera and both feet in frame. Begin with at least half a second of standing, then move. Choose **Full body (preview)** under **Retarget to RPO**, click **Retarget**, and render the MuJoCo preview. Inspect the joint curves, edit a joint, or download the raw 3D pose and the final lab NPZ. The image overlay is the original 2D Vision track, and the raw 3D download contains camera-space XYZ in metres.

For a repeatable command-line run, choose an empty output directory.

```bash
uv run --locked python -m full_body.run /path/to/clip.mov output/full-body --human-height 1.70
```

The output contains the raw Vision JSON, the adapted HHTools human motion NPZ, the HHTools robot CSV, and the lab's `motion.npz`, `motion.json`, and `preview.mp4`. Use metres for the person's height. The browser uses 1.70 m. The first setup downloads the pinned HHTools source, Python dependencies, and RoboParty model assets.

Apple Vision estimates landmark positions. The adapter estimates segment orientations from those positions, uses a neutral foot orientation relative to heading, and aligns the clip to the initial stance. HHTools solves the 23 joint trajectories and root pose with its FRAX CPU backend and built-in `roboto_origin` preset. The lab resamples all channels to 50 Hz and uses MuJoCo for link state and reference playback.

Start with a front-facing wave or shallow squat. Inspect drift during stance, knee angles, and the arm paths before reusing the reference. The preview is kinematic playback. The lab export uses WXYZ quaternions. Before training, check the receiving loader's expected joint and link order, quaternion convention, and link velocity definition.
