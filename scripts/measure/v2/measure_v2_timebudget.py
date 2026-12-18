"""Time budget with S2 spiral search: S0-S4 expert with the 12 s limit lifted.

    MUJOCO_GL=egl python -m scripts.measure.v2.measure_v2_timebudget --workers 2

Cases: every other one of the 214 lying A-2 cases (107) that used S2 in v1 (injected belief error,
perception noise 0) plus the val split with default noise, P2 C3,
recalibrated parameters. The scorer limit is raised to 30 s in the worker
only, so each episode shows how long it actually needs.
"""

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es
from pih.expert import params as P
from pih.sim import peg_task, world_v2
from scripts.measure.v1 import measure_a2 as ma2
from scripts.measure.v2 import calibrate_v2 as C

OUT = Path("docs/results/review/v2/timebudget")
LIMIT = 30.0
_model = None


def _init():
    global _model
    peg_task.TIME_LIMIT = LIMIT
    _model = world_v2.build("P2", "C3")
    ma2._model = _model
    P.apply(P.load())


def a2_job(args):
    return ma2.job(args)


def val_job(args):
    seed, pose = args
    r = es.run(_model, seed, mode=pose)
    return dict(seed=seed, pose=pose, outcome=r.outcome, failure=r.failure, seconds=r.seconds,
                spiral_ticks=r.spiral_ticks, err=r.error_mm)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    v1 = list(csv.DictReader(open("docs/results/review/a2_lying.csv")))
    s2 = [(12, "lying", float(x["e_d"]), float(x["e_p"])) for x in v1 if int(x["s2_ticks"]) > 0][::2]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        a2 = list(ex.map(a2_job, s2, chunksize=4))
        val = list(ex.map(val_job, [(s, m) for s in C.VAL for m in ("upright", "lying")], chunksize=4))
    json.dump(dict(limit=LIMIT, a2=a2, val=val), open(OUT / "timebudget.json", "w"), indent=1, default=float)
    ok = [x for x in a2 if x["outcome"] == "success"]
    t = np.array([x["seconds"] for x in ok])
    print(f"A-2 S2 cases with {LIMIT:g} s: success {len(ok)}/{len(a2)} (12 s: {sum(x <= 12 for x in t)}), "
          f"success time p50 {np.percentile(t, 50):.2f} p90 {np.percentile(t, 90):.2f} p95 {np.percentile(t, 95):.2f} max {t.max():.2f} s")
    for lim in (12, 14, 15, 16, 18, 20, 25, 30):
        print(f"  limit {lim:>2} s -> {sum(x <= lim for x in t)}/{len(a2)}")
    for pose in ("upright", "lying"):
        r = [x for x in val if x["pose"] == pose]
        print(f"val {pose}: {sum(x['outcome'] == 'success' for x in r)}/{len(r)}, time max {max(x['seconds'] for x in r):.2f} s")


if __name__ == "__main__":
    main()
