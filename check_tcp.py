"""Check the differentiable grasp penalty against MuJoCo and numerical gradients."""

import h5py
import mujoco as mj
import numpy as np
import torch

from double_dataset import DOUBLE
from peg_task import build_task
from tcp import GRASP, PinchFK


def main():
    model = build_task()
    d = mj.MjData(model)
    fk = PinchFK(model)
    q = torch.randn(
        32, 6, generator=torch.Generator().manual_seed(42), dtype=torch.float64
    )
    truth = []
    for values in q:
        d.qpos[:6] = values.numpy()
        mj.mj_forward(model, d)
        truth.append(d.site("pinch").xpos.copy())
    np.testing.assert_allclose(fk(q).numpy(), truth, atol=1e-10)
    torch.autograd.gradcheck(fk, q[:2].requires_grad_())
    np.testing.assert_allclose(fk.float()(q.float()).numpy(), truth, atol=2e-6)
    for folder in ("train", "val"):
        paths = list((DOUBLE / folder).glob("*.h5"))
        if len(paths) != {"train": 400, "val": 100}[folder]:
            raise ValueError("Incomplete doubled dataset")
        for path in paths:
            with h5py.File(path) as f:
                stages = f["diagnostics/stage"][:]
                window = GRASP[len(stages)]
                assert stages[window.start] == b"approach"
                np.testing.assert_array_equal(
                    np.flatnonzero(stages == b"grasp"),
                    np.arange(window.start + 1, window.stop),
                )
    print("MuJoCo FK, gradients and grasp windows OK")


if __name__ == "__main__":
    main()
