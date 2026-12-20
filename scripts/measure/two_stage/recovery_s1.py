"""Two-stage plan, step 1: entrance-jam recovery of the S0-S4 expert.

Compares three behaviours at the same S4 entrance jam:
  retreat  (1) current: back off 2.4 mm and descend again
  release  (2) free the pin axially, re-descend vertically at the same XY
  spiral   (3) (2) + local vertical-pin spiral when the rim stalls again

World v2 (P2 pads, C3 solver) with the recalibrated parameters in every worker.
The runs are deterministic, so (2) and (3) reach the jam in exactly the state
(1) had: the modes differ only after the first shallow S4 stall (checked by
the stall time). Truth (pin depth, socket contact, in-hand motion) is read in
the hook for diagnosis only; the controller never sees it.

    python -m scripts.measure.two_stage.recovery_s1 smoke
    python -m scripts.measure.two_stage.recovery_s1 grid      # lying seed 12, belief grid 20 points
    python -m scripts.measure.two_stage.recovery_s1 socket    # real socket moved 1-2 mm (val seeds)
    python -m scripts.measure.two_stage.recovery_s1 nominal   # val 50 x 2, no offset (harm check)
"""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es
from pih.expert import params as P
from pih.sim import peg_task, world_v2
from scripts.measure.v2 import calibrate_v2 as C

OUT = Path("docs/results/two_stage/step1")
MODES = ("retreat", "release", "spiral")
HOLE0 = peg_task.HOLE_XY.copy()
_base = None


def _init():
    global _base
    _base = world_v2.build("P2", "C3")
    P.apply(P.load())


def _model_with_socket(off_mm):
    model = world_v2.copy_model(_base)
    sid = model.body("socket").id
    model.body_pos[sid, :2] = HOLE0 + np.asarray(off_mm) / 1000
    # Scoring uses the moved centre; the expert keeps its own nominal HOLE_XY.
    peg_task.HOLE_XY = HOLE0 + np.asarray(off_mm) / 1000
    return model


def job(args):
    seed, pose, mode, kind, param = args
    off = param if kind == "socket" else (0.0, 0.0)
    model = _model_with_socket(off)
    style = "drag"
    chord = False
    if mode in ("peck", "hybrid"):
        mode, style = "spiral", mode
    if mode == "chord":
        mode, chord = "retreat", True
    if kind == "grid":
        cfg = es.Config(perception_mm=0.0, perception_deg=0.0, belief_err_mm=tuple(param), recovery=mode, rec_style=style, chord_lying=chord)
    else:
        cfg = es.Config(recovery=mode, rec_style=style, chord_lying=chord)
    info = dict(seed=seed, pose=pose, mode="chord" if chord else (mode if style == "drag" else style), kind=kind, param=list(param), stalls=[],
                s1_f=[], s1_lead=[], track=[])
    st = {}

    def in_hand(arm):
        p, R = arm.measured()
        _, tip = peg_task.pin_geometry(arm.data)
        return R.T @ (tip - p)

    def hook(name, arm, **kw):
        if name == "s1_tick":
            info["s1_f"].append(kw["f"].tolist())
            info["s1_lead"].append(float(np.linalg.norm(kw["lead"])))
        elif name == "s4_stall":
            info["stalls"].append([float(kw["t"]), float((es.HEIGHT - kw["z"]) * 1000)])
        elif name == "s4_bottom":
            info["t_bottom"] = float(kw["t"])
        elif name == "rec_candidate":
            m = peg_task.measure(arm.data)
            info["cand_true_depth_mm"] = m.depth * 1000
            info["cand_true_xy_mm"] = m.error * 1000
            info["cand_inserted"] = bool(arm.score.inserted)
            st["hand0"] = in_hand(arm)
        elif name == "rec_search":
            info["search_budget_s"] = float(kw["budget"])
        elif name == "rec_tick":
            info["track"].append(float(np.linalg.norm(kw["goal"] - kw["meas"]) * 1000))
            m = peg_task.measure(arm.data)
            info.setdefault("spiral_true_xy", []).append(round(m.error * 1000, 3))
            info.setdefault("spiral_true_depth", []).append(round(m.depth * 1000, 3))
            info.setdefault("spiral_fz", []).append(round(float(arm.wrench[2]), 2))
        elif name == "rec_end":
            m = peg_task.measure(arm.data)
            info["end_true_depth_mm"] = m.depth * 1000
            info["end_inserted"] = bool(arm.score.inserted)
            info["hand_shift_mm"] = float(np.linalg.norm(in_hand(arm) - st["hand0"]) * 1000)

    t0 = time.time()
    r = es.run(model, seed, mode=pose, cfg=cfg, hook=hook)
    peg_task.HOLE_XY = HOLE0
    info.update(outcome=r.outcome, failure=r.failure, seconds=r.seconds, depth_mm=r.depth_mm,
                tilt_deg=r.tilt_deg, error_mm=r.error_mm, max_force_n=r.max_force_n, backoffs=r.backoffs,
                rec_stage=r.rec_stage, rec_end=r.rec_end, rec_seconds=r.rec_seconds,
                rec_spiral_ticks=r.rec_spiral_ticks, rec_max_lat_n=r.rec_max_lat_n,
                rec_max_moment_nm=r.rec_max_moment_nm, wall_s=time.time() - t0)
    info["track_max_mm"] = max(info["track"]) if info["track"] else None
    if len(info["track"]) > 200:
        info["track"] = info["track"][:200]
    return info


def pool(jobs):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        return list(ex.map(job, jobs, chunksize=1))


def jobs_for(part):
    if part == "smoke":
        return [(12, "lying", m, "grid", (0.0, 2.0)) for m in MODES]
    if part == "grid":
        return [(12, "lying", m, "grid", (float(d), float(p)))
                for d in (-2, -1, 0, 1, 2) for p in (1, 2, 3, 4) for m in MODES]
    if part == "socket":
        offs = [(s * a, 0.0) for a in (1.0, 2.0) for s in (1, -1)] + [(0.0, s * a) for a in (1.0, 2.0) for s in (1, -1)]
        return [(seed, pose, m, "socket", o) for seed in C.VAL[:5] for pose in ("upright", "lying")
                for o in offs for m in MODES]
    if part == "v2grid":
        return [(12, "lying", m, "grid", (float(d), float(p)))
                for d in (-2, -1, 0, 1, 2) for p in (1, 2, 3, 4) for m in ("spiral", "peck")]
    if part == "v2socket":
        offs = [(s * a, 0.0) for a in (1.0, 2.0) for s in (1, -1)] + [(0.0, s * a) for a in (1.0, 2.0) for s in (1, -1)]
        return [(seed, "lying", m, "socket", o) for seed in C.VAL[:10] for o in offs for m in ("retreat", "spiral", "peck")]
    if part == "v3":
        offs = [(s * a, 0.0) for a in (1.0, 2.0) for s in (1, -1)] + [(0.0, s * a) for a in (1.0, 2.0) for s in (1, -1)]
        return ([(seed, "lying", "hybrid", "socket", o) for seed in C.VAL[:10] for o in offs] +
                [(12, "lying", "hybrid", "grid", (float(d), float(p))) for d in (-2, -1, 0, 1, 2) for p in (1, 2, 3, 4)])
    if part == "retilt":
        offs = [(s * a, 0.0) for a in (1.0, 2.0) for s in (1, -1)] + [(0.0, s * a) for a in (1.0, 2.0) for s in (1, -1)]
        return ([(seed, "lying", m, "socket", o) for seed in C.VAL[:10] for o in offs for m in ("retilt", "chord")] +
                [(12, "lying", m, "grid", (float(d), float(p))) for d in (-2, -1, 0, 1, 2) for p in (1, 2, 3, 4)
                 for m in ("retilt", "chord")])
    if part == "nominal_lying":
        return [(seed, "lying", m, "nominal", (0.0, 0.0)) for seed in C.VAL for m in ("retilt", "chord")]
    if part == "nominal":
        return [(seed, pose, m, "nominal", (0.0, 0.0)) for seed in C.VAL for pose in ("upright", "lying")
                for m in ("retreat", "spiral")]
    raise ValueError(part)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("smoke", "grid", "socket", "nominal", "v2grid", "v2socket", "v3", "retilt", "nominal_lying"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = pool(jobs_for(a.part))
    json.dump(rows, open(OUT / f"{a.part}.json", "w"), indent=0, default=float)
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s -> {OUT / (a.part + '.json')}")
    for r in rows[:12] if a.part == "smoke" else []:
        print(r["mode"], r["outcome"], r["failure"], r["stalls"], r["rec_stage"], r["rec_end"],
              f"{r['seconds']:.2f}s", r.get("track_max_mm"), f"{r['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
