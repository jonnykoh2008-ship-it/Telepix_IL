"""Train A (free-space ACT) on the S0-S4 expert's pickup and transfer.

    python -m scripts.two_stage.train_a --root build/two_stage/A --steps 1500 --batch 16 --out build/two_stage/A/act.pt

Same model and training loop as the final ACT (legacy.train_act). The split
check keeps legacy.check_split's intent for these shorter demos: every file is
a completed hand-off, paired across both poses at the same start XY, lengths
are the expert's (92 upright, 146 lying), and every validation position is at
least GAP from every training position.
"""
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np

import legacy.check_split as S
from legacy.expand_dataset import GAP

LENGTHS = {"upright": 92, "lying": 146}


def verify(root, full=True):
    pos = {}
    for split in ("train", "val"):
        pairs = {}
        for f in sorted((Path(root) / split).glob("*.h5")):
            with h5py.File(f) as h:
                if h.attrs["outcome"] != "handoff":
                    raise ValueError(f"{f} is not a completed hand-off")
                pairs.setdefault(int(h.attrs["seed"]), {})[h.attrs["mode"]] = (len(h["action"]), h["diagnostics/pin"][0, :2].copy())
        for seed, m in pairs.items():
            if set(m) != set(LENGTHS):
                raise ValueError(f"{split} seed {seed} is not paired")
            for mode, n in LENGTHS.items():
                if m[mode][0] != n:
                    raise ValueError(f"{split} seed {seed} {mode} has length {m[mode][0]}, expected {n}")
            if not np.allclose(m["upright"][1], m["lying"][1], atol=1e-9):
                raise ValueError(f"{split} seed {seed} poses start at different XY")
        pos[split] = np.array([m["upright"][1] for m in pairs.values()])
        print(split, len(pairs), "paired positions")
    nearest = np.linalg.norm(pos["val"][:, None] - pos["train"][None], axis=2).min(1)
    if nearest.min() < GAP:
        raise ValueError(f"Validation XY within {GAP * 1000:.0f} mm of a training XY")
    print(f"Minimum train-validation distance {nearest.min() * 1000:.4f} mm")


if __name__ == "__main__":
    S.verify = verify
    runpy.run_module("legacy.train_act", run_name="__main__")
