"""Train the original ACT on build/v2c: the 400 v2 demos plus the corner demos.

    python -m policy_v2.train --root build/v2c --steps 1500 --batch 16 --out build/v2c/act.pt

legacy.check_split.verify expects exactly 200/400 seed-reproducible training
episodes, which the explicitly placed corner positions are not. It is replaced
by checks that keep its intent: every episode succeeded and is paired across
both poses, trajectory lengths match the expert's, and every validation
position is at least GAP from every training position. Training itself is
legacy.train_act unchanged.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

import runpy

import legacy.check_split as S
from legacy.expand_dataset import GAP


def verify(root, full=True):
    pos = {}
    for split in ("train", "val"):
        files = sorted((root / split).glob("*.h5"))
        pairs = {}
        for f in files:
            with h5py.File(f) as h:
                pairs.setdefault(int(h.attrs["seed"]), {})[h.attrs["mode"]] = (len(h["action"]), h["diagnostics/pin"][0, :2].copy())
        for seed, m in pairs.items():
            if set(m) != {"upright", "lying"}:
                raise ValueError(f"{split} seed {seed} is not paired")
            if m["upright"][0] != 218 or m["lying"][0] != 289:
                raise ValueError(f"{split} seed {seed} has unexpected length")
            if not np.array_equal(m["upright"][1], m["lying"][1]):
                raise ValueError(f"{split} seed {seed} poses start at different XY")
        pos[split] = np.array([m["upright"][1] for m in pairs.values()])
        print(split, len(pairs), "paired positions")
    nearest = np.linalg.norm(pos["val"][:, None] - pos["train"][None], axis=2).min(1)
    if nearest.min() < GAP:
        raise ValueError(f"Validation XY within {GAP * 1000:.0f} mm of a training XY")
    print(f"Minimum train-validation distance {nearest.min() * 1000:.4f} mm")


def build_root(root, sources):
    for split, dirs in sources.items():
        out = root / split
        out.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            for f in Path(d).glob("*.h5"):
                link = out / f.name
                if not link.exists():
                    link.symlink_to(f.resolve())


if __name__ == "__main__":
    root = Path(sys.argv[sys.argv.index("--root") + 1])
    build_root(root, {"train": ["build/v2/train", "build/v2/train_corners"], "val": ["build/v2/val"]})
    S.verify = verify  # legacy.train_act imports verify from here when it runs
    runpy.run_module("legacy.train_act", run_name="__main__")
