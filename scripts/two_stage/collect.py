"""Two-stage ACT demonstrations (step 2).

    MUJOCO_GL=egl python -m scripts.two_stage.collect A --split train   # expert free space, stops at hand-off
    MUJOCO_GL=egl python -m scripts.two_stage.collect A --split val
    MUJOCO_GL=egl python -m scripts.two_stage.collect B --split train --a build/two_stage/A/act.pt
    MUJOCO_GL=egl python -m scripts.two_stage.collect B --split val   --a build/two_stage/A/act.pt

Common to every worker: world v2 (P2 pads, C3 solver), recalibrated parameters
(params_v2.json), time limit 30 s, corner positions at their listed XY.

A: S0-S4 expert, pickup and transfer only (stop_after_free). File format is the
final ACT's (rgb every 5 ticks, qpos 7, action = joint target 6 + grip applied
over that tick), so legacy.train_act trains A unchanged. Lengths 92 / 146.

B: the trained A drives pickup and transfer (no reset in between), then the
expert does S0..release from the state A left, with entrance-jam recovery
(drag then peck). The real socket may be moved; the expert keeps its nominal
hole and scoring uses the moved centre. Every attempt is saved, failed ones
too. Per tick: phase, recovery sub-stage, joint state, measured pinch pose,
raw wrench estimate and the tare, joint-target and Cartesian commands.
"""

import argparse
import csv
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from pih.expert import expert_search as es
from pih.expert import params as P
from pih.learning.dataset import CHUNK, SHAPE
from pih.sim import peg_task, world_v2

ROOT = Path("build/two_stage")
SPLIT = Path("docs/results/double_split.csv")
CORNERS = Path("policy_v2/corner_seeds.csv")
TIME_LIMIT = 30.0
MODES = ("upright", "lying")
HOLE0 = peg_task.HOLE_XY.copy()
CFG = dict(recovery="spiral", rec_style="hybrid")
_s = {}


def init(a_path=None):
    base = world_v2.build("P2", "C3")
    P.apply(P.load())
    peg_task.TIME_LIMIT = TIME_LIMIT
    es.TIME_LIMIT = TIME_LIMIT
    _s.update(base=base, renderer=mj.Renderer(base, *SHAPE), a=None)
    if a_path:
        from pih.learning.policy import load
        _s["a"] = load(Path(a_path))[0]


def positions(split):
    """(seed, xy or None) in the order of the split table; corners have a fixed XY."""
    seeds = [(int(r["seed"]), None) for r in csv.DictReader(SPLIT.open()) if r["split"] == split]
    if split == "train":
        seeds += [(int(r["seed"]), (float(r["x_m"]), float(r["y_m"]))) for r in csv.DictReader(CORNERS.open())]
    return seeds


def setup(xy, socket_mm):
    model = world_v2.copy_model(_s["base"])
    centre = HOLE0 + np.asarray(socket_mm) / 1000
    model.body_pos[model.body("socket").id, :2] = centre
    peg_task.HOLE_XY = centre            # scoring only; the expert keeps its own HOLE_XY

    def reset(model, seed, *, mode="mixed"):
        data = peg_task.reset(model, seed, mode=mode)
        if xy is not None:
            data.joint("pin_joint").qpos[:2] = xy
            mj.mj_forward(model, data)
        return data

    es.reset = reset
    return model


def render(data):
    r = _s["renderer"]
    r.update_scene(data, camera="policy")
    r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return r.render()


def rot6(R):
    return R[:, :2].T.ravel()


def tag_of(socket_mm):
    return "n" if not any(socket_mm) else f"s{socket_mm[0]:+.1f}_{socket_mm[1]:+.1f}"


def job(args):
    kind, seed, xy, mode, socket_mm, out = args
    model = setup(xy, socket_mm)
    buf = {k: [] for k in ("rgb", "rgb_tick", "qpos", "qvel", "pinch", "wrench", "cmd", "cart",
                           "phase", "sub", "seg", "pin", "time", "gap")}
    info = {"tare": None}
    seg = ["A"]

    def observe(arm, action):
        t = len(buf["cmd"])
        if seg[0] == "A" and t % CHUNK == 0 and kind == "A":
            buf["rgb"].append(render(arm.data))
            buf["rgb_tick"].append(t)
        p, R = arm.measured()
        buf["qpos"].append(arm.data.qpos[:7].copy())
        buf["qvel"].append(arm.data.qvel[:7].copy())
        buf["pinch"].append(np.r_[p, rot6(R)])
        buf["wrench"].append(arm.wrench.copy())
        buf["cmd"].append(arm.cmd.copy())
        buf["cart"].append(action.copy())
        buf["phase"].append(arm.phase.encode())
        buf["sub"].append(arm.sub.encode())
        buf["seg"].append(seg[0].encode())
        buf["pin"].append(arm.data.joint("pin_joint").qpos.copy())
        buf["time"].append(arm.data.time)
        buf["gap"].append(peg_task.gap_mm(arm.data))

    def hook(name, arm, **kw):
        if name == "transfer_end":
            seg[0] = "B"
            info["handoff_tick"] = len(buf["cmd"])
        elif name == "tare":
            info["tare"] = kw["tare"].copy()
        elif name == "s4_stall":
            info.setdefault("stalls", []).append((float(kw["t"]), float((es.HEIGHT - kw["z"]) * 1000)))

    free = None
    if kind == "B":
        from pih.learning.policy import Controller

        def free(arm):
            ctl = Controller(_s["a"])
            while True:
                try:
                    cmds = ctl.predict(render(arm.data), arm.data.qpos[:7].copy())
                except StopIteration:
                    return None
                for c in cmds:
                    arm.phase = "A"
                    arm.joints(c[:6], float(c[6]))
                    if arm.done:
                        return "A:timeout"

    cfg = es.Config(**CFG)
    r = es.run(model, seed, observe, mode=mode, cfg=cfg, hook=hook, free=free, stop_after_free=kind == "A")
    peg_task.HOLE_XY = HOLE0
    row = asdict(r)
    row.pop("phase_ticks")
    row.update(kind=kind, xy="" if xy is None else f"{xy[0]:.5f},{xy[1]:.5f}", socket=tag_of(socket_mm),
               ticks=len(buf["cmd"]), handoff_tick=info.get("handoff_tick", -1),
               first_stall_depth_mm=info["stalls"][0][1] if info.get("stalls") else float("nan"))
    keep = (r.outcome == "handoff") if kind == "A" else True
    if keep and out:
        name = f"{mode}_{seed}" + ("" if kind == "A" else f"_{tag_of(socket_mm)}")
        path = Path(out) / f"{name}.h5"
        tmp = path.with_suffix(".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs.update(seed=seed, mode=mode, hz=peg_task.CONTROL_HZ, chunk=CHUNK, camera="policy", radius=peg_task.RADIUS,
                           outcome=r.outcome, failure=r.failure, socket_mm=np.asarray(socket_mm, float),
                           handoff_tick=info.get("handoff_tick", -1), rec_stage=r.rec_stage, rec_end=r.rec_end,
                           seconds=r.seconds, time_limit=TIME_LIMIT)
            if info["tare"] is not None:
                f.attrs["tare"] = info["tare"]
            if kind == "A":
                f.create_dataset("rgb", data=np.array(buf["rgb"]), compression="lzf", chunks=(1, *SHAPE, 3))
                f["rgb_tick"] = np.array(buf["rgb_tick"])
                f["time"] = np.arange(len(buf["cmd"])) / peg_task.CONTROL_HZ
                f["qpos"] = np.array(buf["qpos"])
                f["qvel"] = np.array(buf["qvel"])
                f["action"] = np.array(buf["cmd"])
                f["diagnostics/stage"] = np.array(buf["phase"])
                f["diagnostics/pin"] = np.array(buf["pin"])
                f["diagnostics/gap_mm"] = np.array(buf["gap"])
            else:
                for k in ("qpos", "qvel", "pinch", "wrench", "cmd", "cart", "time"):
                    f[k] = np.array(buf[k])
                f["phase"] = np.array(buf["phase"])
                f["sub"] = np.array(buf["sub"])
                f["segment"] = np.array(buf["seg"])
                f["diagnostics/pin"] = np.array(buf["pin"])
                f["diagnostics/gap_mm"] = np.array(buf["gap"])
        tmp.replace(path)
    return row


def jobs_for(kind, split, out, socket_plan):
    pos = positions(split)
    if kind == "A":
        return [("A", s, xy, m, (0.0, 0.0), out) for s, xy in pos for m in MODES]
    jobs = [("B", s, xy, m, (0.0, 0.0), out) for s, xy in pos for m in MODES]
    for s, xy, m, off in socket_plan(pos):
        jobs.append(("B", s, xy, m, off, out))
    return jobs


def perturb_plan(pos, n_lying_x=60, n_lying_y=30, n_upright=30):
    """Real socket moved. Lying jams only appeared for x offsets, so they get the most runs."""
    xs = [(1.0, 0.0), (2.0, 0.0), (-1.0, 0.0), (-2.0, 0.0)]
    ys = [(0.0, 1.0), (0.0, 2.0), (0.0, -1.0), (0.0, -2.0)]
    rng = np.random.default_rng(20261220)
    idx = rng.permutation(len(pos))
    plan = []
    for i in idx[:n_lying_x]:
        plan += [(pos[i][0], pos[i][1], "lying", o) for o in xs]
    for i in idx[n_lying_x:n_lying_x + n_lying_y]:
        plan += [(pos[i][0], pos[i][1], "lying", o) for o in ys]
    for i in idx[:n_upright]:
        plan += [(pos[i][0], pos[i][1], "upright", o) for o in xs + ys]
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("A", "B"))
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--a", help="A checkpoint (kind B)")
    ap.add_argument("--limit", type=int, default=0, help="first N positions only (throughput pilot)")
    ap.add_argument("--no-perturb", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = a.out or ROOT / a.kind / a.split
    out.mkdir(parents=True, exist_ok=True)
    plan = (lambda pos: []) if (a.no_perturb or a.split == "val") else perturb_plan
    jobs = jobs_for(a.kind, a.split, str(out), plan)
    if a.limit:
        keep = {s for s, _ in positions(a.split)[: a.limit]}
        jobs = [j for j in jobs if j[1] in keep]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=init,
                             initargs=(a.a,)) as ex:
        rows = []
        for row in ex.map(job, jobs, chunksize=2):
            rows.append(row)
            print(f"{row['seed']:6d} {row['pose']:7s} {row['socket']:12s} {row['outcome']:8s} "
                  f"{row['failure']:14s} t={row['seconds']:5.2f} rec={row['rec_stage']}/{row['rec_end']}", flush=True)
    with (out / "attempts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} attempts in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
