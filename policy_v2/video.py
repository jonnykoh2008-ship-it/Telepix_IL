"""Result videos: frozen ACT rollouts in the v2 world with an overview, a
close-up of the hole and a caption. Observation only; the policy still sees
its own 192x288 camera.

    MUJOCO_GL=egl python -m policy_v2.video

Writes docs/results/videos/<clip>.mp4 and results.mp4 (all clips in order).
"""
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import legacy.evaluate as ev
from pih.learning.dataset import SHAPE
from pih.learning.policy import load
from pih.sim import peg_task as pt
from pih.sim import world_v2

OUT = Path("docs/results/videos")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 1280, 720
CLIPS = [
    ("act_upright_corner_success", "policy_v2/weights/act_v2c.pt", "upright", 10788,
     "ACT (모서리 보강) · 기립 · 모서리 위치 (571, -129) mm · 성공"),
    ("act_upright_corner_failure_before", "policy_v2/weights/act_v2_before_corners.pt", "upright", 10788,
     "ACT (보강 전) · 같은 위치 · y 1.7 mm 어긋나 테두리에 걸린 채 놓음 · 실패"),
    ("act_lying_success", "policy_v2/weights/act_v2c.pt", "lying", 211,
     "ACT (모서리 보강) · 수평 · 성공"),
    ("act_lying_failure", "policy_v2/weights/act_v2c.pt", "lying", 232,
     "ACT (모서리 보강) · 수평 · 진입 실패"),
]


def cameras():
    overview, detail = mj.MjvCamera(), mj.MjvCamera()
    for cam, target, dist, az, el in ((overview, [0.59, 0.14, 0.34], 1.42, 109, -24),
                                      (detail, [0.60, 0.092, 0.012], 0.24, 125, -30)):
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = target
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
    return overview, detail


def caption(pixels, text, sub):
    img = Image.fromarray(pixels)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 54], fill=(20, 24, 30))
    d.text((18, 10), text, font=ImageFont.truetype(FONT, 26), fill=(240, 240, 240))
    d.text((W - 260, 16), sub, font=ImageFont.truetype(FONT, 20), fill=(200, 210, 220))
    return np.asarray(img)


def clip(name, ckpt, pose, seed, text):
    model = world_v2.build("P2", "C3")
    net = load(Path(ckpt))[0]
    overview, detail = cameras()
    path = OUT / f"{name}.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    ticks = round(1 / (model.opt.timestep * pt.CONTROL_HZ))
    orig, state = pt.step, {"n": 0, "last": None}
    with mj.Renderer(model, *SHAPE) as policy_cam, mj.Renderer(model, H, W) as view, \
            subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def frame(data, score):
            view.update_scene(data, camera=overview)
            px = view.render().copy()
            view.update_scene(data, camera=detail)
            px[70:H - 16, 820:W - 16] = (158, 179, 192)
            px[72:H - 18, 822:W - 18] = view.render()[72:H - 18, 432:W - 18 - 390]
            px = caption(px, text, f"t = {data.time:5.2f} s")
            state["last"] = px
            proc.stdin.write(px.tobytes())

        def step(m, d, score):
            meas = orig(m, d, score)
            state["n"] += 1
            if state["n"] % ticks == 0:
                frame(d, score)
            return meas

        pt.step = step
        try:
            row, _, _ = ev.rollout(model, policy_cam, net, seed, pose)
        finally:
            pt.step = orig
        for _ in range(25):  # hold the last frame 1 s
            proc.stdin.write(state["last"].tobytes())
    print(path, row["outcome"], row["first_failure"], f"err {float(row['error_mm']):.3f} mm, depth {float(row['depth_mm']):.1f} mm")
    return path


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [clip(*c) for c in CLIPS]
    lst = OUT / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in paths))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(OUT / "results.mp4")], check=True)
    lst.unlink()
    print(OUT / "results.mp4")


if __name__ == "__main__":
    main()
