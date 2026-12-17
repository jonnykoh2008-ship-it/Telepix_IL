"""MuJoCo peg scene and task scoring, shared by demonstrations and evaluation."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from build_robot import OUT

# Joint targets in radians, pinch site near (0.60, -0.10, z), in metres.
HIGH = np.array([-0.2292, 0.3441, 1.8526, 0.0005, 0.9447, 2.9119])

PIN_XY = np.array([0.60, -0.10])
SPREAD = 0.030
PIN_RADIUS = 0.015
HALF_HEIGHT = 0.035
HOLE_XY = np.array([0.60, 0.10])
RADIUS = 0.020
HEIGHT = 0.020
SIDES = 48
CONTROL_HZ = 25
TIME_LIMIT = 12.0
DWELL = 0.30


def vector(values):
    return " ".join(f"{value:.12g}" for value in values)


def base_scene():
    root = ET.parse(OUT / "robot.xml").getroot()
    world = root.find("worldbody")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(visual, "headlight", ambient=".44 .44 .44", diffuse=".43 .43 .43")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="2")
    ET.SubElement(visual, "rgba", haze=".24 .3 .36 1")
    ET.SubElement(
        world,
        "light",
        pos="0.4 -0.6 1.6",
        dir="-.4 .7 -1",
        directional="true",
        diffuse=".55 .55 .55",
    )
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="0 0 .01", rgba=".19 .24 .29 1"
    )
    pin = ET.SubElement(world, "body", name="pin", pos=vector([*PIN_XY, HALF_HEIGHT]))
    ET.SubElement(pin, "freejoint", name="pin_joint")
    ET.SubElement(
        pin,
        "geom",
        name="pin",
        type="cylinder",
        size=vector([PIN_RADIUS, HALF_HEIGHT]),
        mass=".060",
        rgba="1 .42 .06 1",
    )
    return root


def gap_mm(data):
    centers = data.geom("left_pad1").xpos - data.geom("right_pad1").xpos
    thickness = sum(
        data.model.geom(f"{side}_pad1").size[1] for side in ("left", "right")
    )
    return 1000 * (np.linalg.norm(centers) - thickness)


def build_task():
    """A ring of convex trapezoids preserves an empty bore in MuJoCo."""
    root = base_scene()
    world = root.find("worldbody")
    slope = math.tan(math.pi / SIDES)
    vertices = [
        v
        for z in (0, HEIGHT)
        for x in (RADIUS, 0.060)
        for sign in (-1, 1)
        for v in (x, sign * slope * x, z)
    ]
    ET.SubElement(root.find("asset"), "mesh", name="sector", vertex=vector(vertices))
    socket = ET.SubElement(world, "body", name="socket", pos=vector([*HOLE_XY, 0]))
    for i in range(SIDES):
        ET.SubElement(
            socket,
            "geom",
            type="mesh",
            mesh="sector",
            name=f"wall_{i}",
            euler=vector([0, 0, math.tau * i / SIDES]),
            rgba=".16 .68 .64 1",
        )
    ET.SubElement(
        world,
        "camera",
        name="work",
        pos="1.18 0 .50",
        xyaxes="0 1 0 -.6 0 .8",
        fovy="38",
    )
    path = OUT / "task.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8")
    return mj.MjModel.from_xml_path(str(path))


def reset(model, seed):
    """Return a fresh episode. None selects the nominal fixture for regression only."""
    data = mj.MjData(model)
    data.qpos[:6] = data.ctrl[:6] = HIGH
    if seed is not None:
        offset = np.random.default_rng(seed).uniform(-SPREAD, SPREAD, 2)
        data.joint("pin_joint").qpos[:2] = PIN_XY + offset
    mj.mj_forward(model, data)
    return data


@dataclass(frozen=True)
class Measurement:
    error: float
    tip_z: float
    tilt: float
    grasped: bool
    released: bool

    @property
    def depth(self):
        # Only count penetration below the mouth when the tip is over the bore.
        if self.error > RADIUS:
            return 0.0
        return float(np.clip(HEIGHT - self.tip_z, 0, HEIGHT))

    @property
    def seated(self):
        return self.error <= 0.004 and self.depth >= 0.018 and self.tilt <= 5


def measure(data):
    pin = data.body("pin")
    axis = pin.xmat.reshape(3, 3)[:, 2]
    tip = pin.xpos - HALF_HEIGHT * axis
    pin_id = data.model.geom("pin").id
    touching = set()
    for c in data.contact:
        if pin_id in c.geom:
            other = c.geom[1] if c.geom[0] == pin_id else c.geom[0]
            body = data.model.body(data.model.geom_bodyid[other]).name
            if body not in ("world", "socket"):
                touching.add(body)
    return Measurement(
        error=float(np.linalg.norm(tip[:2] - HOLE_XY)),
        tip_z=float(tip[2]),
        tilt=math.degrees(math.acos(max(-1.0, min(1.0, axis[2])))),
        grasped={"left_pad", "right_pad"} <= touching,
        released=bool(not touching and gap_mm(data) >= 60),
    )


@dataclass
class Score:
    """Update once per physics step. Terminal outcomes are latched."""

    lifted: bool = False
    inserted: bool = False
    stable_steps: int = 0
    outcome: str = "running"

    def update(self, m, time, dt):
        if self.outcome != "running":
            return
        if not m.grasped and not self.inserted:
            self.lifted = False
        if m.grasped and m.tip_z >= 0.030:
            self.lifted = True
        if (
            self.lifted
            and m.grasped
            and m.depth >= 0.005
            and m.error <= RADIUS - PIN_RADIUS
        ):
            self.inserted = True
        if self.inserted and m.seated and m.released:
            self.stable_steps += 1
        else:
            self.stable_steps = 0
        if self.stable_steps * dt >= DWELL and time <= TIME_LIMIT + 1e-9:
            self.outcome = "success"
        elif time >= TIME_LIMIT - 1e-9:
            self.outcome = "timeout"


def step(model, data, score):
    mj.mj_step(model, data)
    # MuJoCo's contact and Cartesian arrays refer to the pre-integration pose.
    mj.mj_forward(model, data)
    m = measure(data)
    score.update(m, data.time, model.opt.timestep)
    return m


def apply_action(model, data, score, action):
    """Linear interpolation of one absolute 7D command over one control period."""
    ticks = round(1 / (model.opt.timestep * CONTROL_HZ))
    if not np.isclose(ticks * model.opt.timestep * CONTROL_HZ, 1):
        raise ValueError("Control period must be a multiple of the physics timestep")
    start = data.ctrl.copy()
    delta = action - start
    for i in range(1, ticks + 1):
        data.ctrl[:] = start + delta * (i / ticks)
        m = step(model, data, score)
        if score.outcome == "timeout":
            break
    return m
