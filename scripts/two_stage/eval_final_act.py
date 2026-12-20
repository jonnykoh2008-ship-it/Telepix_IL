"""Final ACT under the two-stage harness (same world, time limit and socket move).

    MUJOCO_GL=egl python -m scripts.two_stage.eval_final_act            # val 10 x 2 poses, socket +-2 mm in x

The final ACT runs its whole fixed trajectory; afterwards its last command is
held until the score resolves.
"""
import csv, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from scripts.two_stage import collect as C

def init():
    C.init("policy_v2/weights/act_v2c.pt")

def ep(job):
    from pih.expert import expert_search as es
    from pih.learning.policy import Controller
    from pih.sim import peg_task
    seed, xy, mode, off = job
    model = C.setup(xy, off)
    def free(arm):
        ctl = Controller(C._s["a"]); last = None
        while True:
            try:
                cmds = ctl.predict(C.render(arm.data), arm.data.qpos[:7].copy())
            except StopIteration:
                break
            for c in cmds:
                arm.phase = "A"; arm.joints(c[:6], float(c[6])); last = c
                if arm.done or arm.score.outcome != "running":
                    return "ACT:end"
        while not arm.done and arm.score.outcome == "running":
            arm.joints(last[:6], float(last[6]))
        return "ACT:end"
    r = es.run(model, seed, mode=mode, cfg=es.Config(), free=free)
    peg_task.HOLE_XY = C.HOLE0
    row = asdict(r); row.pop("phase_ticks"); row["socket"] = C.tag_of(off); return row

if __name__ == "__main__":
    jobs = [(s, xy, m, o) for s, xy in C.positions("val")[:10] for m in C.MODES for o in ((2.0, 0.0), (-2.0, 0.0))]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=init) as ex:
        rows = list(ex.map(ep, jobs))
    with open("docs/results/two_stage/step3/final_act_socket_x2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for p in C.MODES:
        for s in ("s+2.0_+0.0", "s-2.0_+0.0"):
            x = [a for a in rows if a["pose"] == p and a["socket"] == s]
            print(p, s, sum(a["outcome"] == "success" for a in x), "/", len(x))
