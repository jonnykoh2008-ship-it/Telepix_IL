"""Frozen ACT final XY error, v1 vs v2 world (val split).

    python -m scripts.eval.plot_act_world
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("docs/results/review/v2/act")
COL = {"v1": "#8a8a8a", "v2": "#257de0"}
rows = {w: list(csv.DictReader(open(D / f"act_{w}.csv"))) for w in COL}
rng = np.random.default_rng(0)
fig, a = plt.subplots(figsize=(6.4, 4.2))
a.spines[["top", "right"]].set_visible(False)
a.grid(axis="y", color="#e6e6e6", lw=0.8)
a.set_axisbelow(True)
for i, pose in enumerate(("upright", "lying")):
    for k, (w, col) in enumerate(COL.items()):
        r = [x for x in rows[w] if x["pose"] == pose]
        e = np.minimum([float(x["error_mm"]) for x in r], 3.0)
        x = i + (k - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(e))
        a.scatter(x, e, s=14, color=col, edgecolor="white", lw=0.6, zorder=3,
                  label=f"{w} world" + (" (P0 C0, trained here)" if w == "v1" else " (P2 C3)") if i == 0 else None)
        ok = sum(y["outcome"] == "success" for y in r)
        a.text(i + (k - 0.5) * 0.36, 3.12, f"{ok}/50", ha="center", fontsize=8, color="#1f1f1f")
a.axhline(0.5, color="#8a8a8a", ls="--", lw=1)
a.text(1.6, 0.52, "FR-02 0.5 mm", fontsize=7, color="#8a8a8a", ha="right", va="bottom")
a.set_yscale("symlog", linthresh=0.5)
a.set_ylim(0, 3.4)
a.set_yticks([0, 0.25, 0.5, 1, 2, 3], ["0", "0.25", "0.5", "1", "2", "≥3"])
a.set_xticks([0, 1], ["upright", "lying"])
a.set_xlim(-0.6, 1.6)
a.set_ylabel("final XY error (mm)")
a.set_title("Original ACT, frozen weights, val split", fontsize=10, loc="left")
a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
fig.tight_layout()
fig.savefig(D / "act_world.png", dpi=130)
print(D / "act_world.png")
