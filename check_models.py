"""Validate runs on identical seeds and summarize pre-grasp XY and rotation errors."""

import csv

import h5py
import mujoco as mj
import numpy as np
import torch

from check_il import check_predictions
from dataset import CHUNK, MODES
from double_dataset import DOUBLE
from peg_task import build_task
from policy import load
from tcp import GRASP


def inspect(model, name, expected, train):
    net, seeds = load(DOUBLE / f"{name}.pt")
    if set(seeds) != train:
        raise ValueError("Model trained on a different split")
    for pose in MODES:
        check_predictions(net, DOUBLE / "val" / f"{pose}_211.h5")
    d = mj.MjData(model)

    def pose_at(cmd):
        d.qpos[:6] = cmd[:6]
        mj.mj_forward(model, d)
        site = d.site("pinch")
        return site.xpos.copy(), site.xmat.reshape(3, 3).copy()

    folder = DOUBLE / f"{name}_val"
    with (folder / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {(r["pose"], r["seed"]) for r in rows} != set(
        expected
    ):
        raise ValueError("Incorrect validation episodes")
    scores = {}
    for row in rows:
        key = row["pose"], row["seed"]
        np.testing.assert_allclose(
            [float(row[k]) for k in ("x_mm", "y_mm")], expected[key], atol=1e-8, rtol=0
        )
        trace = folder / row["trace"]
        with (
            h5py.File(DOUBLE / "val" / trace.with_suffix(".h5").name) as f,
            np.load(trace) as saved,
        ):
            a = saved["action"]
            assert (
                np.isfinite(a).all()
                and len(saved["rgb"]) == (len(a) + CHUNK - 1) // CHUNK
            )
            tick = GRASP[len(f["action"])].start
            p, r = pose_at(a[tick])
            ref, rot = pose_at(f["action"][tick])
        angle = np.degrees(np.arccos(np.clip((np.trace(rot.T @ r) - 1) / 2, -1, 1)))
        scores[key] = [
            row["outcome"] == "success",
            1000 * np.linalg.norm((p - ref)[:2]),
            angle,
        ]
    for pose in MODES:
        values = np.array([v for k, v in scores.items() if k[0] == pose])
        print(
            name,
            pose,
            int(values[:, 0].sum()),
            "successes, mean mm and degrees",
            values[:, 1:].mean(0),
        )
    return {k for k, v in scores.items() if v[0]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = build_task()
    with (DOUBLE / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (p, r["seed"]): np.array([float(r["x_m"]), float(r["y_m"])]) * 1000
        for r in rows
        if r["split"] == "val"
        for p in MODES
    }
    train = {int(r["seed"]) for r in rows if r["split"] == "train"}
    assert len(expected) == 100 and len(train) == 200
    results = {
        name: inspect(model, name, expected, train) for name in ("plain", "bc", "act")
    }
    print(
        "Successes unique to each BC variant",
        {
            name: len(results[name] - results[other])
            for name, other in [("plain", "bc"), ("bc", "plain")]
        },
    )
