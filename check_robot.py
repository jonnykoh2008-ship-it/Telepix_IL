"""FR-01: check the URDF conversion and exercise a physical grasp in MuJoCo."""

import argparse
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build_robot import OUT

# Joint targets in radians, pinch site near (0.60, -0.10, z), in metres.
HIGH = np.array([-0.2292, 0.3441, 1.8526, 0.0005, 0.9447, 2.9119])
LOW = np.array([-0.2292, 0.4721, 1.9176, 0.0006, 0.7517, 2.9118])


def check_joints(model):
    source = ET.parse(OUT / "a0912.urdf")
    joints = source.findall("joint[@type='revolute']")
    assert len(joints) == 6
    assert model.nu == 7 and model.actuator("fingers_actuator").id == 6
    np.testing.assert_allclose(model.actuator_ctrlrange[6], [0, 255])
    for i, joint in enumerate(joints):
        limit = joint.find("limit")
        name = joint.get("name")
        limits = [float(limit.get(k)) for k in ("lower", "upper")]
        effort = float(limit.get("effort"))
        assert model.joint(name).limited[0] and model.actuator(name).id == i
        assert model.jnt_actfrclimited[i] and model.actuator_ctrllimited[i]
        assert model.actuator_trnid[i, 0] == model.joint(name).id == i
        np.testing.assert_allclose(model.joint(name).range, limits)
        np.testing.assert_allclose(model.actuator(name).ctrlrange, limits)
        np.testing.assert_allclose(
            model.jnt_actfrcrange[model.joint(name).id], [-effort, effort]
        )

        # Compare each positive rotation with the URDF fixed-axis RPY chain.
        data = mj.MjData(model)
        data.qpos[:6] = data.ctrl[:6] = HIGH
        data.ctrl[i] += 0.05
        mj.mj_step(model, data, nstep=1000)
        assert abs(data.qpos[i] - data.ctrl[i]) < 0.003, name
        pos, rot = np.zeros(3), np.eye(3)
        for j, q in zip(joints, data.qpos[:6]):
            origin = j.find("origin")
            pos += rot @ np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            rot = rot @ Rotation.from_euler("xyz", rpy).as_matrix()
            rot = rot @ Rotation.from_rotvec(axis * q).as_matrix()
        mj.mj_forward(model, data)
        np.testing.assert_allclose(data.body("link_6").xpos, pos, atol=1e-5)
        np.testing.assert_allclose(data.body("link_6").xmat, rot.ravel(), atol=1e-5)
    print("URDF joint ranges, efforts, six positive rotations and flange poses OK")


def make_scene():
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
    pin = ET.SubElement(world, "body", name="pin", pos=".6 -.1 .035")
    ET.SubElement(pin, "freejoint")
    ET.SubElement(
        pin,
        "geom",
        name="pin",
        type="cylinder",
        size=".015 .035",
        mass=".060",
        rgba="1 .42 .06 1",
    )
    path = OUT / "check.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8")
    return mj.MjModel.from_xml_path(str(path))


def gap_mm(data):
    centers = data.geom("left_pad1").xpos - data.geom("right_pad1").xpos
    thickness = sum(
        data.model.geom(f"{side}_pad1").size[1] for side in ("left", "right")
    )
    return 1000 * (np.linalg.norm(centers) - thickness)


def check_empty(model):
    data = mj.MjData(model)
    data.qpos[:6] = data.ctrl[:6] = HIGH
    for command in (0, 255, 0):
        data.ctrl[6] = command
        mj.mj_step(model, data, nstep=1000)
        gap = gap_mm(data)
        print(f"Empty gripper command {command}: pad gap ~{gap:.2f} mm")
        assert gap < 1 if command else 83 < gap < 87


def grasp(model, render=None):
    data = mj.MjData(model)
    data.qpos[:6] = data.ctrl[:6] = HIGH
    mj.mj_forward(model, data)
    pads = {"left_pad", "right_pad"}
    stages = [
        ("approach", LOW, 0, 1000),
        ("close", LOW, 200, 750),
        ("lift", HIGH, 200, 1000),
        ("hold", HIGH, 200, 750),
        ("lower", LOW, 200, 1000),
        ("release", LOW, 0, 750),
        ("retreat", HIGH, 0, 1000),
    ]
    step = 0
    for stage, target, grip, duration in stages:
        start = data.ctrl.copy()
        end = np.r_[target, grip]
        for t in range(duration):
            u = min(1.0, (t + 1) / (0.8 * duration))
            data.ctrl[:] = start + (end - start) * u * u * (3 - 2 * u)
            mj.mj_step(model, data)
            touching = set()
            for contact in data.contact:
                a, b = (model.geom(g) for g in contact.geom)
                if "pin" in (a.name, b.name):
                    other = b if a.name == "pin" else a
                    if other.name == "floor":
                        continue
                    touching.add(model.body(other.bodyid[0]).name)
                else:
                    raise AssertionError(f"{stage}: unexpected contact {a.id}, {b.id}")
            assert touching <= pads, touching
            if stage == "hold":
                assert touching == pads and data.body("pin").xpos[2] > 0.115
            if render and step % 40 == 0:
                render(data)
            step += 1
        height = data.body("pin").xpos[2]
        print(
            f"{stage:9} pin center {height * 1000:6.2f} mm, contacts: {sorted(touching)}"
        )
        if stage in ("close", "lift"):
            assert touching == pads
        if stage in ("release", "retreat"):
            assert not touching and abs(height - 0.035) < 0.001 and gap_mm(data) > 83
    assert not any(w.number for w in data.warning)
    print("Two-pad grasp, lift, hold and release OK")


def record(model):
    overview, detail = mj.MjvCamera(), mj.MjvCamera()
    for cam, target, distance, azimuth, elevation in [
        (overview, [0.59, 0.14, 0.34], 1.42, 109, -24),
        (detail, [0.60, -0.10, 0.115], 0.44, 100, -25),
    ]:
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = target
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    path = OUT / "grasp.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mj.Renderer(model, 720, 1280) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):

        def frame(data):
            renderer.update_scene(data, camera=overview)
            pixels = renderer.render()
            renderer.update_scene(data, camera=detail)
            pixels[26:694, 838:1262] = (158, 179, 192)
            pixels[28:692, 840:1260] = renderer.render()[28:692, 430:850]
            proc.stdin.write(pixels.tobytes())

        grasp(model, frame)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so verification assertions are enabled")
    if not (OUT / "robot.xml").exists():
        parser.error("Run python build_robot.py first")
    robot = mj.MjModel.from_xml_path(str(OUT / "robot.xml"))
    check_joints(robot)
    check_empty(robot)
    scene = make_scene()
    if args.video:
        record(scene)
    else:
        grasp(scene)
