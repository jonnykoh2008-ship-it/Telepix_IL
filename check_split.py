"""Verify paired demonstration data and reserve unseen BC/ACT test positions."""

import csv

import h5py
import numpy as np

from dataset import CHUNK, MODES, ROOT, SHAPE
from peg_task import build_task, reset


def main():
    model = build_task()
    positions = set()
    rows = []
    for split, seeds in (
        ("train", range(24)),
        ("val", range(200, 204)),
        ("test", range(1000, 1050)),
    ):
        if split != "test":
            expected = {f"{mode}_{seed}.h5" for seed in seeds for mode in MODES}
            with (ROOT / split / "attempts.csv").open() as f:
                attempts = list(csv.DictReader(f))
            attempted = {f"{r['pose']}_{r['seed']}.h5" for r in attempts}
            if attempted != expected or len(attempts) != len(expected):
                raise ValueError(f"Missing or duplicate attempts in {split}")
            expected = {
                f"{r['pose']}_{r['seed']}.h5"
                for r in attempts
                if r["outcome"] == "success"
            }
            if {p.name for p in (ROOT / split).glob("*.h5")} != expected:
                raise ValueError(f"Incomplete or unexpected files in {split}")
        for seed in seeds:
            xy = tuple(reset(model, seed).body("pin").xpos[:2])
            if xy in positions:
                raise ValueError(f"Repeated XY at seed {seed}")
            positions.add(xy)
            rows.append((split, seed, *xy))
            for mode in MODES:
                initial = reset(model, seed, mode=mode).joint("pin_joint").qpos
                np.testing.assert_array_equal(initial[:2], xy)
                if split == "test" or f"{mode}_{seed}.h5" not in expected:
                    continue
                with h5py.File(ROOT / split / f"{mode}_{seed}.h5") as f:
                    np.testing.assert_array_equal(f["diagnostics/pin"][0], initial)
                    n = len(f["action"])
                    ticks = np.arange(0, n, CHUNK)
                    np.testing.assert_array_equal(f["rgb_tick"][:], ticks)
                    if (
                        not n
                        or f["rgb"].shape != (len(ticks), *SHAPE, 3)
                        or any(f[k].shape != (n, 7) for k in ("qpos", "action"))
                    ):
                        raise ValueError(f"Invalid shapes in {f.filename}")
        print(split, len(seeds), "paired positions")
    with (ROOT / "split.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["split", "seed", "x_m", "y_m"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
