# RPO Motion Lab · Humanoice × Chula

เว็บแล็บในเครื่องสำหรับ **วิดีโอ → 2D/3D keypoints → RPO joint trajectory → MuJoCo** ใช้ CPU สำหรับ pose และ retarget ส่วน preview ใช้ OpenGL ในเครื่อง ไม่ต้องมี RunPod, Isaac หรือ checkpoint การเทรน

[Student quick start (English)](STUDENT-GUIDE.md)

## เริ่มแล็บ

[ติดตั้ง uv](https://docs.astral.sh/uv/getting-started/installation/) แล้วเตรียมแล็บก่อนคลาส รองรับ Windows x64, Linux x64 และ Apple Silicon Mac ทุกเครื่องใช้ MediaPipe เป็นค่าเริ่มต้น ส่วน Apple Vision เป็นตัวเลือกบน macOS 14+

```sh
uv sync --locked
uv run --locked python setup_assets.py
uv run --locked python -m full_body.setup_hhtools
uv run --locked python serve.py
```

เปิด [http://127.0.0.1:8020](http://127.0.0.1:8020) ในเบราว์เซอร์ หากพอร์ตไม่ว่างใช้ `uv run --locked python serve.py --port 8021` แล้วเปิดพอร์ตใหม่ ดาวน์โหลดผลก่อนปิดเซิร์ฟเวอร์ด้วย Ctrl+C

- เปิด **Track an MP4 or MOV** เพื่อรัน MediaPipe หรือเริ่มจาก **Load wave sample** แล้วลอง retarget แขนหรือ Full body สำหรับวิดีโอที่เห็นทั้งตัว
- ดู [Student guide](STUDENT-GUIDE.md) สำหรับวิธีเตรียมเครื่องและแก้ปัญหาบน Windows/Linux

## โจทย์ในห้อง 12–15 นาที

1. โหลด sample และลาก Playhead ไปช่วงยกมือ บันทึกค่า `x, y, confidence` ของข้อมือหนึ่งเฟรม ชี้ว่าค่าเป็นสัดส่วนภาพและ y เพิ่มลงด้านล่าง
2. เลือก Right แล้วกด Retarget ดูกราฟ `right_arm_roll_joint` และเปิดตารางเพื่อดูตำแหน่ง (rad) กับความเร็ว (rad/s) ของทั้ง 23 ข้อ ลองรันใหม่ด้วย smoothing 0 และ 5 แล้วเทียบจังหวะเปลี่ยนท่าและความแกว่ง
3. กด Render MuJoCo preview แล้วดูว่าแขนขึ้นถูกข้างไหม และแขนลงกลับได้ตามคลิปแค่ไหน ส่ง `motion.npz` และรูปกราฟหนึ่งรูปเป็นผลของแล็บ

ชุดตัวอย่างมี keypoints ของคลิปเดิมและวิดีโอเปรียบเทียบก่อน–หลังแก้ข้อใน MuJoCo

## แกะโค้ดและรันเองจาก CLI

```sh
# เริ่มจากข้อมูลตัวอย่าง
uv run --locked python pipeline.py retarget examples/wave-pose.json output --side right --smoothing 2
uv run --locked python pipeline.py preview output/motion.npz output/preview.mp4

# หรือสกัดวิดีโอด้วย MediaPipe ก่อน
uv run --locked python pipeline.py track my-wave.mov output/pose.json
uv run --locked python pipeline.py retarget output/pose.json output --side right --smoothing 2
```

- `pose_tracking.py` ใช้ MediaPipe เก็บ 2D keypoints และ 3D landmarks; `extract_pose.swift` เป็นตัวเลือก Apple Vision บน Mac
- `pipeline.py` กรองจุด confidence ต่ำกว่า 0.45 ประมาณค่าช่วงว่าง และ fit มุมแขนด้วย SciPy least squares เทียบเวกเตอร์แขนในภาพกับโครง RPO ความลึกเป็นค่าประมาณ ขา ลำตัว และแขนอีกข้างคงอยู่ในท่ายืน
- `motion.npz` มี `joint_pos`, `joint_vel` ขนาด `T × 23`, ข้อมูล 24 links, ชื่อข้อต่อและ links, `time_s`, `fps=50` และ quaternion แบบ WXYZ ไฟล์ `motion.json` มีค่าตำแหน่งและความเร็วรายเฟรม ขีดจำกัด และ metadata ที่ใช้ตรวจในเว็บ
- `preview` ตั้ง `qpos` แล้วเรียก `mj_forward` เพื่อดูท่าอ้างอิง ช่วงนี้ไม่มี PPO หรือการทดสอบการทรงตัวแบบ closed loop ถ้าจะใช้ NPZ ไปเทรน ให้เทียบชื่อ ลำดับข้อต่อ และ quaternion order กับ motion loader ของ RoboLab เวอร์ชันที่เลือก แล้วตรวจว่า reference เริ่มและจบในท่าที่ต้องการ

สคริปต์ setup ดาวน์โหลด MJCF และ meshes จาก snapshot `rpo_description aa332a3` ของ RoboParty ขอบเขตใน `assets/rpo.json` เป็นช่วงร่วมจาก URDF, MJCF และ archived Isaac ที่ใช้ในเดโมเดิม ใช้ตรวจ reference ตัวอย่างนี้

### ลองแก้ท่าเองหลัง Retarget

เลือกข้อต่อในช่อง **Joint to plot or edit** เช่น `right_arm_roll_joint` แล้วกรอกเวลาเริ่ม–จบ (วินาที) หรือเลื่อน Playhead แล้วเลือก **Use playhead as start/end** ลองใช้ช่วง **2.60–4.08 s** และ **Offset −15°** แล้วกด **Apply & replay** เพื่อเทียบเส้นก่อนและหลังบนกราฟและดูท่าใน MuJoCo

มุมที่เพิ่มจะค่อย ๆ ขึ้นจากศูนย์แล้วลงกลับเป็นศูนย์ที่ปลายช่วง ระบบแสดงมุมที่ใส่จริง หากต้องลดจากที่ขอเพื่ออยู่ในช่วงมุมของแล็บ แต่ละ edit ต่อจากท่าปัจจุบันและคำนวณความเร็วและ link state ใหม่ กด **Restore retarget** เพื่อกลับไปท่าต้นฉบับ หรือดาวน์โหลด NPZ เวอร์ชันที่แก้ไว้ก่อนเริ่มใหม่

### Full-body preview

See [full-body setup and walkthrough](full_body/README.md) for MediaPipe + RoboParty HHTools on Windows, Linux, or Mac.
