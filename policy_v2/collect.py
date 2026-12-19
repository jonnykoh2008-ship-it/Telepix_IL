"""v2 demonstrations for the original ACT pipeline (fixed-length expert.py).

    MUJOCO_GL=egl python -m policy_v2.collect --split val
    MUJOCO_GL=egl python -m policy_v2.collect --split train

World P2 C3 with pih/expert/params_v2.json applied (release pre-offset for the
lying pose). Positions and file format are those of build/double
(docs/results/double_split.csv, legacy check_split.verify), so legacy.train_act
runs unchanged on --root build/v2.
"""

import argparse
import csv
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj

from pih.expert import params as P
from pih.learning.dataset import MODES, SHAPE, collect
from pih.sim import world_v2

ROOT = Path("build/v2")
_state = {}


def _init():
    model = world_v2.build("P2", "C3")
    P.apply(P.load())
    _state.update(model=model, renderer=mj.Renderer(model, *SHAPE))


def _reset_at(xy):
    """expert.reset with the start XY replaced before the first physics step."""
    from pih.expert import expert as E
    from pih.sim import peg_task

    def reset(model, seed, *, mode="mixed"):
        data = peg_task.reset(model, seed, mode=mode)
        data.joint("pin_joint").qpos[:2] = xy
        mj.mj_forward(model, data)
        return data

    E.reset = reset if xy is not None else peg_task.reset


def job(args):
    seed, mode, out = args[:3]
    _reset_at(args[3] if len(args) > 3 else None)
    row = collect(_state["model"], _state["renderer"], Path(out), seed, mode)
    print(seed, mode, row["outcome"], row["first_failure"], flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "val", "corners"), required=True,
                    help="corners: policy_v2/corner_seeds.csv into build/v2/train_corners")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = ROOT / ("train_corners" if a.split == "corners" else a.split)
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    if a.split == "corners":
        pos = list(csv.DictReader(open("policy_v2/corner_seeds.csv")))
        jobs = [(int(r["seed"]), m, str(out), (float(r["x_m"]), float(r["y_m"]))) for r in pos for m in MODES]
    else:
        seeds = [int(r["seed"]) for r in csv.DictReader(open("docs/results/double_split.csv")) if r["split"] == a.split]
        jobs = [(s, m, str(out)) for s in seeds for m in MODES]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        rows = list(ex.map(job, jobs, chunksize=4))
    with (out / "attempts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["seed"], r["pose"])))
    ok = sum(r["outcome"] == "success" for r in rows)
    print(f"Saved {ok}/{len(rows)} to {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
