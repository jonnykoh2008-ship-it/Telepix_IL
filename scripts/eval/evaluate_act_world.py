"""Frozen original ACT (build/double/act.pt) on the val split, v1 or v2 world.

    MUJOCO_GL=egl python -m scripts.eval.evaluate_act_world --world v1
    MUJOCO_GL=egl python -m scripts.eval.evaluate_act_world --world v2

v1 is build_task() (the world the ACT was trained and validated in), v2 is
P2 C3. Weights and policy code are unchanged; the rollout is the original
legacy.evaluate.rollout. Results go to docs/results/review/v2/act/.
"""

import argparse
import csv
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import torch

from legacy.evaluate import rollout
from pih.learning.dataset import SHAPE
from pih.learning.policy import load
from pih.sim import world_v2
from pih.sim.peg_task import build_task

CKPT = Path("build/double/act.pt")
SHA = "9df142a692dcdff16fc18cacf2bf7a5d33ccae5acf394d087db7009e64e2279c"
OUT = Path("docs/results/review/v2/act")
_state = {}


def _init(world, ckpt=str(CKPT)):
    torch.set_num_threads(1)
    model = build_task() if world == "v1" else world_v2.build("P2", "C3")
    _state.update(model=model, renderer=mj.Renderer(model, *SHAPE), net=load(Path(ckpt))[0])


def job(args):
    seed, mode = args
    row, _, _ = rollout(_state["model"], _state["renderer"], _state["net"], seed, mode)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", choices=("v1", "v2"), required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N val seeds only (timing)")
    ap.add_argument("--checkpoint", type=Path, default=CKPT, help="default: the original selected ACT")
    ap.add_argument("--tag", default="", help="output name suffix")
    a = ap.parse_args()
    if a.checkpoint == CKPT:
        assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == SHA, "not the selected ACT weights"
    seeds = [int(r["seed"]) for r in csv.DictReader(open("docs/results/double_split.csv")) if r["split"] == "val"]
    if a.limit:
        seeds = seeds[: a.limit]
    jobs = [(s, m) for s in seeds for m in ("upright", "lying")]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(a.world, str(a.checkpoint))) as ex:
        rows = list(ex.map(job, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"act_{a.world}{a.tag}{'_limit' if a.limit else ''}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == m]
        print(f"ACT {a.world} {m}: {sum(x['outcome'] == 'success' for x in r)}/{len(r)}")
    print(path)


if __name__ == "__main__":
    main()
