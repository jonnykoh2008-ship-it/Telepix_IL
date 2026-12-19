"""Extra training positions around the four workspace corners.

    python -m policy_v2.corners --per-corner 10

The evaluation range is +-30 mm around PIN_XY. The random split left two
corners almost without training positions, and validation positions fill
those corners, so positions at least GAP (5 mm) from every val/test position
cannot be added inside the range there. Training positions are therefore
drawn from the corner squares 20..35 mm (|dx| and |dy|), i.e. partly outside
the evaluation range, at least GAP from all val/test positions and 2 mm from
each other. Every corner gets the same number. Writes policy_v2/corner_seeds.csv
(seed draws the remaining randomness: height, lying azimuth).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from legacy.expand_dataset import GAP
from pih.sim.peg_task import PIN_XY

OUT = Path("policy_v2/corner_seeds.csv")
LO, HI = 0.020, 0.035


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-corner", type=int, default=10)
    a = ap.parse_args()
    split = list(csv.DictReader(open("docs/results/double_split.csv")))
    used = {int(r["seed"]) for r in split}
    guard = np.array([[float(r["x_m"]), float(r["y_m"])] for r in split if r["split"] in ("val", "test")])
    rng = np.random.default_rng(20261219)
    rows, pts, seed = [], [], 600000
    for c in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        n = 0
        while n < a.per_corner:
            xy = PIN_XY + np.array(c) * rng.uniform(LO, HI, 2)
            if np.linalg.norm(guard - xy, axis=1).min() < GAP:
                continue
            if pts and np.linalg.norm(np.array(pts) - xy, axis=1).min() < 0.002:
                continue
            while seed in used:
                seed += 1
            rows.append((f"{c[0]:+d}{c[1]:+d}", seed, *xy)); pts.append(xy); seed += 1; n += 1
    with OUT.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["corner", "seed", "x_m", "y_m"]); w.writerows(rows)
    d = (np.array(pts) - PIN_XY) * 1000
    print(f"{len(rows)} positions -> {OUT}; outside +-30 mm: {int(np.sum(np.abs(d).max(1) > 30))}")


if __name__ == "__main__":
    main()
