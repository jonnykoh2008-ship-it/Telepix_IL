"""Validate runs on identical seeds and summarize pre-grasp XY and rotation errors."""

import argparse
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
from tcp import GRASP, PinchFK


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
    fk = PinchFK(model)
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
            window = GRASP[len(f["action"])]
            tick = window.start
            xyz = fk(
                torch.as_tensor(
                    np.stack([a[window, :6], f["action"][window, :6]]),
                    dtype=torch.float64,
                )
            )
            mean_mm = (
                1000 * torch.linalg.vector_norm(xyz[0] - xyz[1], dim=-1).mean().item()
            )
            p, r = pose_at(a[tick])
            ref, rot = pose_at(f["action"][tick])
        angle = np.degrees(np.arccos(np.clip((np.trace(rot.T @ r) - 1) / 2, -1, 1)))
        scores[key] = [
            row["outcome"] == "success",
            1000 * np.linalg.norm((p - ref)[:2]),
            angle,
            mean_mm,
        ]
    for pose in MODES:
        values = np.array([v for k, v in scores.items() if k[0] == pose])
        print(
            name,
            pose,
            int(values[:, 0].sum()),
            "successes, mean XY mm, rotation degrees, grasp XYZ mm",
            values[:, 1:].mean(0),
        )
    return {k for k, v in scores.items() if v[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--act-pair", action="store_true", help="Compare ACT with and without TCP loss"
    )
    args = parser.parse_args()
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
    pair = ("act", "act_tcp") if args.act_pair else ("plain", "bc")
    names = pair if args.act_pair else (*pair, "act")
    results = {name: inspect(model, name, expected, train) for name in names}
    for name, other in (pair, pair[::-1]):
        exclusive = results[name] - results[other]
        print(name, "unique successes", len(exclusive), sorted(exclusive))
