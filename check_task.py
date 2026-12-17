"""FR-02 regression tests. The fixed trajectory is only valid at the nominal start."""

import argparse
from dataclasses import replace

import mujoco as mj
import numpy as np

from build_robot import OUT
from peg_task import (
    HALF_HEIGHT,
    HEIGHT,
    HIGH,
    HOLE_XY,
    PIN_XY,
    SPREAD,
    TIME_LIMIT,
    Score,
    build_task,
    measure,
    reset,
    step,
)
from record import record

# Fixed test configurations in radians. Keep fingertips above the socket rim.
PICK = [-0.2291898, 0.4597076, 1.9134094, 0.0005866, 0.7682721, 2.911777]
ABOVE = [0.1010759, 0.3440839, 1.8526213, 0.0005031, 0.9446839, 3.2421698]
PLACE = [0.1011065, 0.4556292, 1.9119515, 0.0005833, 0.7738085, 3.2420779]


def nominal(model, render=None):
    data = reset(model, None)
    score = Score()
    stages = [
        ("approach", PICK, 0, 1000),
        ("grasp", PICK, 200, 750),
        ("lift", HIGH, 200, 1000),
        ("transfer", ABOVE, 200, 1300),
        ("insert", PLACE, 200, 1000),
        ("release", PLACE, 0, 750),
        ("retreat", ABOVE, 0, 1000),
    ]
    frame = 0
    for stage, q, grip, ms in stages:
        start = data.ctrl.copy()
        target = np.r_[q, grip]
        for i in range(ms):
            u = min(1.0, (i + 1) / (0.80 * ms))
            data.ctrl[:] = start + (target - start) * u * u * (3 - 2 * u)
            m = step(model, data, score)
            if render and frame % 40 == 0:
                render(data)
            frame += 1
        print(
            stage,
            f"error={m.error * 1000:.2f} mm depth={m.depth * 1000:.2f} mm tilt={m.tilt:.2f} deg",
            score,
        )
        if stage == "lift":
            assert score.lifted and m.grasped
        if stage == "insert":
            assert score.inserted and m.grasped and score.outcome == "running"
    assert score.outcome == "success" and m.seated and m.released
    assert not any(w.number for w in data.warning)


def check_starts(model):
    positions = []
    for seed in range(20):
        data = reset(model, seed)
        xy = data.body("pin").xpos[:2].copy()
        np.testing.assert_array_equal(xy, reset(model, seed).body("pin").xpos[:2])
        assert np.max(np.abs(xy - PIN_XY)) <= SPREAD
        mj.mj_step(model, data, nstep=200)
        assert measure(data).tilt < 1 and not measure(data).seated
        positions.append(tuple(xy))
    assert len(set(positions)) == 20
    print("20 distinct, repeatable starts OK")


def check_camera(model):
    """Use renderer IDs only for visibility diagnostics, never as policy input."""
    counts = []
    with mj.Renderer(model, height=160, width=240) as renderer:
        renderer.enable_segmentation_rendering()
        for seed in range(20):
            renderer.update_scene(reset(model, seed), camera="work")
            ids, types = renderer.render().transpose(2, 0, 1)
            bodies = model.geom_bodyid[ids[types == mj.mjtObj.mjOBJ_GEOM]]
            counts.append(
                [
                    np.count_nonzero(bodies == model.body(name).id)
                    for name in ("pin", "socket")
                ]
            )
    assert np.min(counts) > 0
    print("Minimum visible pixels (pin, socket):", np.min(counts, axis=0))


def check_placement(model):
    # Diagnostic initial conditions only. No pose writes after simulation starts.
    for offset, label in [(0, "aligned"), (0.018, "rim"), (0.040, "top")]:
        data = reset(model, None)
        data.joint("pin_joint").qpos[:3] = [
            HOLE_XY[0] + offset,
            HOLE_XY[1],
            HALF_HEIGHT + HEIGHT + 0.001,
        ]
        score = Score()
        for _ in range(650):
            m = step(model, data, score)
        assert score.outcome == "running" and not score.lifted
        if offset == 0:
            assert m.seated and m.released
            aligned = m
        else:
            assert not m.seated and m.depth < 0.001
            assert any(
                model.geom(g).name.startswith("wall_")
                for g in data.contact.geom.flatten()
            )
        print(f"{label}: geometric fit={m.seated}, task success=False")
    return aligned


def check_scoring(aligned):
    dt = 0.001
    # Dropping the pin and touching it again in the bore must not score.
    dropped = Score(lifted=True)
    dropped.update(aligned, dt, dt)
    dropped.update(replace(aligned, grasped=True, released=False), 2 * dt, dt)
    assert not dropped.inserted
    # Isolate the final release condition and verify the continuous dwell window.
    for failure in (
        replace(aligned, released=False),
        replace(aligned, tilt=6),
        replace(aligned, tip_z=0.004),
        replace(aligned, error=0.0045),
    ):
        score = Score(lifted=True, inserted=True)
        for i in range(1, 300):
            score.update(aligned, i * dt, dt)
        assert score.outcome == "running"
        score.update(failure, 0.300, dt)
        assert score.stable_steps == 0
        for i in range(301, 601):
            score.update(aligned, i * dt, dt)
        assert score.outcome == "success"
    score = Score()
    score.update(aligned, TIME_LIMIT, dt)
    assert score.outcome == "timeout"
    print("Grip, tilt, depth, offset, continuous dwell and timeout checks OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable checks")
    if not (OUT / "robot.xml").is_file():
        parser.error("Run python build_robot.py first")
    model = build_task()
    check_starts(model)
    check_scoring(check_placement(model))
    if args.camera:
        check_camera(model)
    if args.video:
        record(
            model, nominal, OUT / "insertion.mp4", ([0.60, 0, 0.095], 0.71, 166, -38)
        )
    else:
        nominal(model)
    print("Peg-in-hole task checks OK")
