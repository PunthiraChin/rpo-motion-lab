const byId = (id) => document.getElementById(id);
const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map((el) => [el.id, el]));
const human = byId("human-video");
const robot = byId("robot-video");
let pose;
let poseRun;
let motion;
let motionRun;
let original;
let busy = false;
let fullBodyAvailable = false;
let sourceHasVideo = false;

function status(message, error = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", error);
}

async function api(path, body) {
  const binary = body instanceof File;
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": binary ? "application/octet-stream" : "application/json"},
    body: binary ? body : JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Lab file is unavailable.");
  return response.json();
}

function disableControls() {
  ui.sample.disabled = ui["video-file"].disabled = ui.tracker.disabled = busy;
  ui.fit.disabled = busy || !poseRun;
  ui.render.disabled = busy || !motionRun;
  ui.editor.disabled = busy || !motionRun;
  ui["reset-edit"].disabled = !original || motionRun === original.result.run;
}

async function run(message, action) {
  if (busy) return;
  busy = true;
  disableControls();
  status(message);
  try {
    await action();
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    disableControls();
  }
}

function setVideo(element, url) {
  element.pause();
  if (url) element.src = url;
  else element.removeAttribute("src");
  element.hidden = !url;
  element.load();
}

function replaceRows(tbody, rows) {
  tbody.replaceChildren(...rows.map((values) => {
    const row = document.createElement("tr");
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

function drawPose(frame) {
  const canvas = ui.skeleton;
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  const scale = Math.min((width - 20) / pose.width, (height - 20) / pose.height);
  const viewWidth = pose.width * scale;
  const viewHeight = pose.height * scale;
  ctx.fillStyle = "#152820";
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  const points = frame.image_xy_conf || {};
  const x = (point) => (width - viewWidth) / 2 + point[0] * viewWidth;
  const y = (point) => (height - viewHeight) / 2 + point[1] * viewHeight;
  for (const side of ["left", "right"]) {
    ctx.strokeStyle = side === "right" ? "#f0c87b" : "#83c8aa";
    ctx.lineWidth = 3;
    for (const chain of [
      ["neck_1", "shoulder_1", "forearm", "hand"],
      ["root", "upLeg", "leg", "foot"],
    ]) {
      for (let i = 1; i < chain.length; i++) {
        const name = (part) => ["root", "neck_1"].includes(part) ? part + "_joint" : side + "_" + part + "_joint";
        const a = points[name(chain[i - 1])];
        const b = points[name(chain[i])];
        if (!a || !b || Math.min(a[2], b[2]) < 0.45) continue;
        ctx.beginPath();
        ctx.moveTo(x(a), y(a));
        ctx.lineTo(x(b), y(b));
        ctx.stroke();
      }
    }
  }
  for (const point of Object.values(points)) {
    ctx.fillStyle = point[2] >= 0.45 ? "#fbfaeb" : "#9e7765";
    ctx.beginPath();
    ctx.arc(x(point), y(point), 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  const selected = ui.side.value + "_";
  const current = Object.entries(points).filter(([name]) => ui.side.value === "full" || (name.startsWith(selected) && /shoulder|forearm|hand/.test(name)));
  replaceRows(ui.points, current.sort(([a], [b]) => a.localeCompare(b)).map(([name, point]) =>
    [name, ...point.map((value) => value.toFixed(3))]
  ));
  if (current.length === 0) replaceRows(ui.points, [["No arm landmarks", "—", "—", "—"]]);
}

function drawMotion(t) {
  if (!motion) return;
  const frame = Math.min(Math.round(t * motion.fps), motion.time_s.length - 1);
  const joint = Number(ui.joint.value);
  const values = motion.joint_pos.map((row) => row[joint]);
  const canvas = ui.plot;
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  const start = 66;
  const end = width - 24;
  const top = 20;
  const bottom = height - 32;
  const duration = motion.time_s.at(-1);
  const before = motion.edits?.length ? original.data.joint_pos.map((row) => row[joint]) : values;
  const min = Math.min(...values, ...before);
  const max = Math.max(...values, ...before);
  const lo = min - Math.max(.05, (max - min) * .1);
  const hi = max + Math.max(.05, (max - min) * .1);
  const x = (seconds) => start + (end - start) * seconds / duration;
  const y = (angle) => bottom - (bottom - top) * (angle - lo) / (hi - lo);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "14px system-ui";
  ctx.fillStyle = "#57434b";
  ctx.strokeStyle = "#ddd1c2";
  for (let tick = 0; tick <= 4; tick++) {
    const value = lo + (hi - lo) * tick / 4;
    ctx.fillText(value.toFixed(2), 12, y(value) + 5);
    ctx.beginPath();
    ctx.moveTo(start, y(value));
    ctx.lineTo(end, y(value));
    ctx.stroke();
  }
  ctx.fillText("rad", 12, height - 10);
  ctx.fillText("0.0 s", start, height - 10);
  ctx.textAlign = "right";
  ctx.fillText(duration.toFixed(2) + " s", end, height - 10);
  ctx.textAlign = "left";
  ctx.lineWidth = 2;
  if (before !== values) {
    ctx.strokeStyle = "#8b727a";
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    before.forEach((angle, i) => ctx.lineTo(x(motion.time_s[i]), y(angle)));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.strokeStyle = "#bd114a";
  ctx.beginPath();
  values.forEach((angle, i) => ctx.lineTo(x(motion.time_s[i]), y(angle)));
  ctx.stroke();
  ctx.fillStyle = "#9c6000";
  ctx.beginPath();
  ctx.arc(x(motion.time_s[frame]), y(values[frame]), 5, 0, Math.PI * 2);
  ctx.fill();
  const interval = motion.limits_rad[joint].map((v) => v.toFixed(3));
  ui.limits.textContent = "Frame " + frame + " · " + values[frame].toFixed(3) +
    " rad · lab interval [" + interval.join(", ") + "] rad";
  const link = Number(ui.link.value);
  const vector = (key) => motion[key][frame][link].map((v) => v.toFixed(4)).join(", ");
  ui["link-values"].textContent = [
    "World position (m)       " + vector("body_pos_w"),
    "Orientation (WXYZ)       " + vector("body_quat_w"),
    "Linear velocity (m/s)    " + vector("body_lin_vel_w"),
    "Angular velocity (rad/s) " + vector("body_ang_vel_w"),
  ].join("\n");
  replaceRows(ui.joints, motion.joint_names.map((name, i) => [
    name, motion.joint_pos[frame][i].toFixed(4), motion.joint_vel[frame][i].toFixed(4),
    motion.limits_rad[i].map((value) => value.toFixed(3)).join(" to "),
  ]));
}

function timeChanged(t, source) {
  if (!pose) return;
  const max = Number(ui.time.max);
  t = Math.max(0, Math.min(max, t));
  ui.time.value = t;
  ui.timestamp.textContent = t.toFixed(2) + " s";
  const first = pose.frames[0].time_s;
  const frame = pose.frames.reduce((closest, candidate) =>
    Math.abs(candidate.time_s - first - t) < Math.abs(closest.time_s - first - t) ? candidate : closest
  );
  drawPose(frame);
  drawMotion(t);
  for (const video of [robot, human]) {
    if (video !== source && !video.hidden && video.readyState && Math.abs(video.currentTime - t) > .06) {
      video.currentTime = Math.min(t, video.duration);
    }
  }
}

function updateFitOptions() {
  const full = ui["full-body-option"];
  full.hidden = full.disabled = !(fullBodyAvailable && sourceHasVideo);
  if (full.disabled && ui.side.value === "full") ui.side.value = "right";
  ui["arm-smoothing"].hidden = ui.side.value === "full";
}

async function openPose(path, file) {
  const result = await api(path, file || {});
  pose = await read(result.pose);
  poseRun = result.run;
  sourceHasVideo = Boolean(result.video);
  updateFitOptions();
  motion = null;
  motionRun = null;
  original = null;
  ui["pose-panel"].hidden = false;
  ui["motion-panel"].hidden = true;
  ui["save-pose"].href = result.pose;
  ui.time.disabled = false;
  ui.time.max = (pose.frames.at(-1).time_s - pose.frames[0].time_s).toFixed(2);
  setVideo(human, result.video);
  setVideo(robot);
  timeChanged(0);
  status(pose.frames.length + " source frames loaded. Scrub the keypoints or pick a retargeting mode.");
}

ui.sample.onclick = () => run("Loading the sample…", () => openPose("/api/sample"));
ui["video-file"].onchange = (event) => {
  const file = event.target.files[0];
  if (file) run("Tracking human keypoints…", () => openPose("/api/video?tracker=" + ui.tracker.value, file));
  event.target.value = "";
};

function showMotion(result, data) {
  motion = data;
  motionRun = result.run;
  setVideo(robot);
  ui["save-json"].href = result.motion;
  ui["save-motion"].href = result.npz;
  const pose3d = result.pose3d || original?.result.pose3d;
  ui["save-pose3d"].hidden = !pose3d;
  if (pose3d) ui["save-pose3d"].href = pose3d;
  const detail = motion.method || (motion.side + " arm retarget · smoothing " + motion.smoothing +
    " · longest keypoint gap " + Math.max(...Object.values(motion.longest_interpolated_gap_s)).toFixed(2) + " s");
  ui.summary.textContent = motion.time_s.length + " frames at " + motion.fps + " Hz · 23 joints · " + detail;
  ui.fields.textContent = Object.entries(motion.fields).map(([key, shape]) =>
    key + "  [" + shape.join(", ") + "]").join("\n");
  const edit = motion.edits?.at(-1);
  ui["edit-result"].hidden = !edit;
  if (edit) {
    ui["edit-result"].textContent = motion.edits.length + " edit(s) · Last edit: " + edit.joint + " · " +
      edit.start_s.toFixed(2) + "–" + edit.end_s.toFixed(2) + " s · " + edit.applied_deg.toFixed(1) +
      "° applied of " + edit.requested_deg + "° requested. Dashed line = original.";
  }
  ui["motion-panel"].hidden = false;
  timeChanged(Number(ui.time.value));
}

ui.fit.onclick = () => run(ui.side.value === "full"
  ? "Fitting all 23 RPO joints with HHTools…"
  : "Fitting joint angles and calculating link state…", async () => {
  const result = await api("/api/retarget", {run: poseRun, side: ui.side.value, smoothing: ui.smooth.value});
  const data = await read(result.motion);
  original = {result, data};
  ui.joint.replaceChildren(...data.joint_names.map((joint, i) => new Option(joint, i)));
  ui.joint.value = data.joint_names.indexOf(data.method ? "right_arm_roll_joint" : data.active_joints[1]);
  ui.link.replaceChildren(...data.body_names.map((name, i) => new Option(name, i)));
  const last = data.time_s.at(-1);
  ui["edit-start"].max = last;
  ui["edit-end"].max = last;
  ui["edit-start"].value = (Math.round(last * .35 * data.fps) / data.fps).toFixed(2);
  ui["edit-end"].value = (Math.round(last * .55 * data.fps) / data.fps).toFixed(2);
  showMotion(result, data);
  status("Retarget complete. Inspect the joint trace, edit a joint or render the preview.");
});

async function renderPreview(from = 0, play = false) {
  const result = await api("/api/preview", {run: motionRun});
  robot.addEventListener("loadedmetadata", () => {
    robot.currentTime = Math.min(from, robot.duration);
    if (play) robot.play().catch(() => {});
  }, {once: true});
  setVideo(robot, result.video + "?v=" + Date.now());
  timeChanged(from);
}

ui.render.onclick = () => run("Rendering the reference in MuJoCo…", async () => {
  await renderPreview();
  status("MuJoCo preview ready. Press Play or scrub to compare with the motion data.");
});

ui["use-start"].onclick = () => { ui["edit-start"].value = Number(ui.time.value).toFixed(2); };
ui["use-end"].onclick = () => { ui["edit-end"].value = Number(ui.time.value).toFixed(2); };

ui["apply-edit"].onclick = () => run("Updating the joint trajectory…", async () => {
  const result = await api("/api/edit", {
    run: motionRun,
    joint: motion.joint_names[Number(ui.joint.value)],
    start_s: ui["edit-start"].value,
    end_s: ui["edit-end"].value,
    degrees: ui["edit-offset"].value,
  });
  showMotion(result, await read(result.motion));
  status("Edit applied. Rendering the updated motion in MuJoCo…");
  await renderPreview(Math.max(0, motion.edits.at(-1).start_s - 0.25), true);
  robot.scrollIntoView({block: "center"});
  status("Edited motion ready. The graph shows the original as a dashed line.");
});

ui["reset-edit"].onclick = () => run("Restoring the original retarget…", async () => {
  showMotion(original.result, original.data);
  await renderPreview();
  status("Original retarget restored and preview ready.");
});

ui.smooth.oninput = () => { ui["smooth-value"].textContent = ui.smooth.value; };
ui.side.onchange = () => {
  updateFitOptions();
  timeChanged(Number(ui.time.value));
};
ui.joint.onchange = () => drawMotion(Number(ui.time.value));
ui.link.onchange = () => drawMotion(Number(ui.time.value));
ui.time.oninput = () => {
  human.pause();
  robot.pause();
  timeChanged(Number(ui.time.value));
};
for (const video of [human, robot]) {
  video.onplay = () => (video === human ? robot : human).pause();
  video.ontimeupdate = () => {
    const other = video === human ? robot : human;
    if (!video.hidden && (!video.paused || video.seeking) && other.paused) timeChanged(video.currentTime, video);
  };
}

read("/api/info").then((info) => {
  fullBodyAvailable = info.full_body_tracking;
  updateFitOptions();
  ui["video-label"].hidden = !info.video_tracking;
  ui["tracker-label"].hidden = !info.apple_tracking;
}).catch((error) => status(error.message, true));
