"""Summarize B demonstrations: outcomes, recovery counts by direction, timing.

    python -m scripts.two_stage.summarize_b build/two_stage/B/train
"""
import collections
import csv
import json
import sys
from pathlib import Path


def direction(tag):
    if tag == "n":
        return "none"
    x, y = (float(v) for v in tag[1:].split("_"))
    return ("+x" if x > 0 else "-x") if x else ("+y" if y > 0 else "-y")


def main(path):
    rows = list(csv.DictReader(open(Path(path) / "attempts.csv")))
    out = {}
    for pose in ("upright", "lying"):
        for d in ("none", "+x", "-x", "+y", "-y"):
            rs = [r for r in rows if r["pose"] == pose and direction(r["socket"]) == d]
            if not rs:
                continue
            jam = [r for r in rs if r["rec_stage"]]
            ok = [r for r in rs if r["outcome"] == "success"]
            rescued = [r for r in jam if r["outcome"] == "success"]
            out[f"{pose} {d}"] = dict(
                runs=len(rs), success=len(ok), success_12s=sum(float(r["seconds"]) <= 12 for r in ok),
                jams=len(jam), rescued=len(rescued),
                rescue_seconds=sorted(round(float(r["rec_seconds"]), 1) for r in rescued),
                failures=dict(collections.Counter(r["failure"] for r in rs if r["outcome"] != "success")))
    for k, v in out.items():
        print(f"{k:14s} runs {v['runs']:4d} success {v['success']:4d} (12s {v['success_12s']:4d}) "
              f"jams {v['jams']:3d} rescued {v['rescued']:3d} fails {v['failures']}")
    json.dump(out, open(Path(path) / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
