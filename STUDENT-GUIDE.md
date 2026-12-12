# RPO Motion Lab
**Humanoice × Chula · Software / AI**

Turn a short video into a motion reference for the RoboParty Origin (RPO). You’ll extract human keypoints, retarget the motion, then edit and replay it in MuJoCo. This is a local lab. You can do the core wave exercise without renting a GPU.

## Before class · Windows, Mac and Linux

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/). Open a fresh terminal and run `uv --version` to check it. uv sets up Python 3.12 and the lab’s dependencies.
2. Use Windows x64 (PowerShell), Linux x64 (terminal), or an Apple Silicon Mac (Terminal). For Linux see the graphics prerequisites under troubleshooting.
3. On GitHub, choose **Code → Download ZIP** or clone the repository. If using a ZIP, extract it first. Open your terminal in the extracted repository folder. On Windows, open the folder in File Explorer, type `powershell` in the address bar, and press Enter. Run these commands:

   ```sh
   uv sync --locked
   uv run --locked python setup_assets.py
   uv run --locked python -m full_body.setup_hhtools
   uv run --locked python serve.py
   ```

4. Wait for Terminal to print **Open http://127.0.0.1:8020**, then open that address in your browser on the same machine. Keep Terminal open. The first setup downloads Python libraries, the MediaPipe model and the pinned RoboParty/HHTools assets. After setup, reopening the lab only takes `uv run --locked python serve.py` from this folder.

**Quick test before class:** Click **Load wave sample → Retarget → Render MuJoCo preview**. If you can play the robot’s wave, you’re ready.

## In class · 12–15 minutes

| Step | What to do | What to check |
|---|---|---|
| **1. Record** | Film one person from the front for **5–8 s**. Stand still, wave with one arm, then return to the starting pose. | Keep the waving arm visible. For full-body retargeting, include both feet throughout. Use an upright `.mp4` or `.mov`. |
| **2. Track the pose** | Click **Track an MP4 or MOV** and choose your clip. You can also start with **Load wave sample**. | Scrub the playhead. Find the wrist and read its `x`, `y` and confidence for one frame. |
| **3. Retarget to RPO** | Pick the performer’s left or right arm, or choose **Full body (preview)** for your own full-body clip, then click **Retarget**. | Confirm it’s the intended robot arm. Inspect the joint-angle plot and click **Render MuJoCo preview**. |
| **4. Edit and replay** | Select a joint, set a start and end time, and enter a small angle offset. For the sample, try `right_arm_roll_joint`, **2.60–4.08 s**, **−15°**. Click **Apply & replay**. | Compare the edited curve with the dashed original. Look for the change in the video. **Restore retarget** returns to the original fit. |

**Hand in:** Download the edited **motion NPZ** and take one screenshot of the before/after graph. In one sentence, name the joint you edited and what changed in the replay.

## Wave-edit example

In the bundled wave example, the `−15°` change peaks around **3.34 s**. Scrub there and compare the solid edited line with the dashed original. Watch the [side-by-side robot replay](examples/wave-joint-edit-before-after.mp4). Then click **Restore retarget** and repeat with `+15°`. What changed when you flipped the sign?

## Optional · Full-body retargeting

The full-body mode uses MediaPipe 3D and RoboParty HHTools on all supported systems. After setup, upload a video with both feet in frame, and choose **Full body (preview)**. The [full-body guide](full_body/README.md) includes CLI instructions. On macOS 14+ you may also choose Apple Vision if you already have Xcode Command Line Tools. The bundled keypoint sample demonstrates the one-arm mode.

## If something doesn’t work

- **Video upload:** Use an MP4 or MOV up to 64 MiB. The lab processes the first 15 seconds. If the wrist disappears or the preview picks the wrong side, film again from the front and check whether the source is mirrored.
- **Linux graphics:** Ubuntu/Debian users may need `sudo apt install libgl1 libglfw3 libglib2.0-0 libportaudio2` before setup. Run the lab from a graphical desktop; MuJoCo needs OpenGL.
- **Windows graphics:** Run locally in PowerShell with Windows x64 and normal graphics drivers. If you get a missing Microsoft runtime DLL, install the Microsoft Visual C++ Redistributable (x64).
- **Port in use:** Run `uv run --locked python serve.py --port 8021` and open the URL Terminal prints.
- **The browser tab can’t connect:** Run the server from the unzipped folder and leave it running. Save downloads before pressing **Ctrl+C** in Terminal because run results are temporary.
- **Model assets or packages could not download:** Use an internet connection and retry the specific setup command. The setup downloads pinned RoboParty assets and the Google pose model, and verifies the required files.

## What the lab produces

Each `motion.npz` is a reference trajectory with positions and velocities for **23 joints at 50 Hz**, plus pose and velocity arrays for the robot’s links. The preview uses MuJoCo forward kinematics to display that trajectory. Policy training and closed-loop tests are separate stages of the classroom demonstration.

If you want to inspect the code, start with `pose_tracking.py` (MediaPipe), `pipeline.py` (retargeting and preview), and `serve.py` (local web server). For the robot model, the setup script uses [RoboParty’s pinned description files](https://github.com/Roboparty/rpo_description/tree/aa332a3c0a3c8a9d77e6df73c4c9698af0678b32). The bundled sample contains the tracked keypoints.
