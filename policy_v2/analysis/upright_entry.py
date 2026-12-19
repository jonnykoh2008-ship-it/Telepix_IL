"""Upright entry analysis: tip XY error over the hole and grasp loss, val split.

    MUJOCO_GL=egl python -m policy_v2.analysis.upright_entry build/v2/act.pt docs/results/review/v2/act/upright_entry_retrained2.json
"""
import csv
import json
import sys

import numpy as np
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
_s = {}
def init(ck):
    import torch, mujoco as mj
    torch.set_num_threads(1)
    from pih.sim import world_v2
    from pih.learning.dataset import SHAPE
    from pih.learning.policy import load
    m = world_v2.build("P2", "C3"); _s.update(m=m, r=mj.Renderer(m, *SHAPE), net=load(ck)[0])
def job(seed):
    from pih.sim import peg_task as pt
    from pih.sim.peg_task import HOLE_XY, HEIGHT, pin_geometry
    import legacy.evaluate as ev
    orig = pt.step; st = {"was": False}
    def step(m, d, score):
        meas = orig(m, d, score)
        axis, tip = pin_geometry(d); e = (tip[:2] - HOLE_XY) * 1000
        near = np.linalg.norm(e) < 20
        if meas.grasped and near and tip[2] < HEIGHT + 0.003 and "rim" not in st:
            st["rim"] = dict(t=round(d.time, 2), xy=e.round(2).tolist(), tilt=round(meas.tilt, 2))
        if st["was"] and not meas.grasped and "lost" not in st and near:
            st["lost"] = dict(t=round(d.time, 2), depth=round(meas.depth * 1000, 2), xy=e.round(2).tolist(), tilt=round(meas.tilt, 2))
        st["was"] = meas.grasped
        return meas
    pt.step = step
    row, _, _ = ev.rollout(_s["m"], _s["r"], _s["net"], seed, "upright")
    pt.step = orig
    return dict(seed=seed, outcome=row["outcome"], failure=row["first_failure"], x=float(row["x_mm"]), y=float(row["y_mm"]), rim=st.get("rim"), lost=st.get("lost"))
if __name__ == "__main__":
    ck, out = sys.argv[1:3]
    seeds = [int(r["seed"]) for r in csv.DictReader(open("docs/results/double_split.csv")) if r["split"] == "val"]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), initializer=init, initargs=(ck,)) as ex:
        rows = list(ex.map(job, seeds))
    json.dump(rows, open(out, "w"), indent=1)
