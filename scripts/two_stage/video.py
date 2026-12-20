"""Videos for model B (transfer policy + insertion policy; code names A / B).

    MUJOCO_GL=egl python -m scripts.two_stage.video

Same views and captions as policy_v2/video.py. Episodes are the evaluation
episodes (scripts.two_stage.b_policy / eval_final_act), recorded by wrapping
the simulator step; observation only.
Writes docs/results/videos/two_stage_*.mp4 and two_stage.mp4 (all clips).
"""
import subprocess
from pathlib import Path

import mujoco as mj
import torch

from pih.expert import expert_search as es
from policy_v2.video import H, OUT, W, cameras, caption
from scripts.two_stage import b_policy as B
from scripts.two_stage import collect as C
from scripts.two_stage import eval_final_act as FA

LABEL = {"A": "이송 정책", "B": "삽입 정책"}
CLIPS = [
    # name, runner, seed, pose, socket (mm), caption, max seconds shown
    ("two_stage_lying_nominal", "two", 211, "lying", (0.0, 0.0),
     "모델 B · 수평 시작 · 소켓 기본 위치 · 성공", 30.0),
    ("two_stage_lying_socket_final_act", "final", 332, "lying", (2.0, 0.0),
     "A-v2 · 수평 시작 · 소켓 x +2 mm 이동 · 걸린 채 그리퍼를 열어 실패", 14.0),
    ("two_stage_lying_socket_recovery", "two", 332, "lying", (2.0, 0.0),
     "모델 B · 같은 조건 · 걸림 복구를 거쳐 성공 (복구 확인 사례: 수평 성공 10건 중 6건)", 30.0),
]


def record(name, runner, seed, pose, socket, text, max_t):
    if runner == "two":
        B._einit("policy_v2/weights/two_stage_A.pt", "policy_v2/weights/two_stage_B.pt")
        run = B._episode
    else:
        FA.init()
        run = FA.ep
    overview, detail = cameras()
    path = OUT / f"{name}.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    orig_step, orig_exec = es.step, es.Arm._execute
    st = {"n": 0, "last": None, "phase": "", "ticks": None}
    base = C._s["base"]
    st["ticks"] = round(1 / (base.opt.timestep * C.peg_task.CONTROL_HZ))
    with mj.Renderer(base, H, W) as view, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def step(m, d, score):
            meas = orig_step(m, d, score)
            st["n"] += 1
            if st["n"] % st["ticks"] == 0 and d.time <= max_t:
                view.update_scene(d, camera=overview)
                px = view.render().copy()
                view.update_scene(d, camera=detail)
                px[70:H - 16, 820:W - 16] = (158, 179, 192)
                px[72:H - 18, 822:W - 18] = view.render()[72:H - 18, 432:W - 18 - 390]
                part = LABEL.get(st["phase"], "") if runner == "two" else ""
                px = caption(px, text, f"{part}  t = {d.time:5.2f} s".strip())
                st["last"] = px
                proc.stdin.write(px.tobytes())
            return meas

        def execute(self, q, grip, p, R):
            st["phase"] = self.phase
            return orig_exec(self, q, grip, p, R)

        es.step, es.Arm._execute = step, execute
        try:
            row = run((seed, None, pose, socket))
        finally:
            es.step, es.Arm._execute = orig_step, orig_exec
        for _ in range(25):
            proc.stdin.write(st["last"].tobytes())
    print(path, row["outcome"], row["failure"], f"{row['seconds']:.2f}s")
    return path


def main():
    torch.set_num_threads(2)
    paths = [record(*c) for c in CLIPS]
    lst = OUT / "list_two_stage.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in paths))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(OUT / "two_stage.mp4")], check=True)
    lst.unlink()
    print(OUT / "two_stage.mp4")


if __name__ == "__main__":
    main()
