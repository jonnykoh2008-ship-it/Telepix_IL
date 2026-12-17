"""Differentiable A0912 pinch-site position using MuJoCo's reference joint axes."""

import mujoco as mj
import torch
from torch import nn

# Last approach command through the last grasp command, zero-based.
GRASP = {218: slice(39, 59), 289: slice(57, 77)}


class PinchFK(nn.Module):
    def __init__(self, model):
        super().__init__()
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        for name, values in (
            ("axes", d.xaxis[:6]),
            ("origins", d.xanchor[:6]),
            ("home", d.site("pinch").xpos),
            ("reference", model.qpos0[:6]),
        ):
            self.register_buffer(name, torch.tensor(values))

    def forward(self, q):
        # Apply world-frame rotations from the wrist back to the base.
        theta = q - self.reference
        point = self.home.expand_as(q[..., :3])
        for j in reversed(range(6)):
            offset = point - self.origins[j]
            axis = self.axes[j].expand_as(offset)
            angle = theta[..., j : j + 1]
            tangent = torch.linalg.cross(axis, offset)
            point = (
                point
                + angle.sin() * tangent
                + (1 - angle.cos()) * torch.linalg.cross(axis, tangent)
            )
        return point

    def grasp_mm(self, commands, length):
        q = commands.transpose(1, 2).flatten(0, 1)[GRASP[length], :, :6]
        return self(q) * 1000
