"""FR-03: scripted IK demonstrator for the seeded peg task."""

import argparse
import csv
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from build_robot import OUT
from peg_task import HIGH, Score, apply_action, build_task, measure, reset
from record import record

DOWN = np.diag([1.0, -1.0, -1.0]).ravel()


class IKError(RuntimeError):
    """No joint-limited solution within the requested pose tolerance."""


def solve(model, scratch, xyz, initial):
    """Solve for pinch position and vertical flange orientation on scratch data."""

    def residual(q):
        scratch.qpos[:6] = q
        # Site poses require the full position pass.
        mj.mj_fwdPosition(model, scratch)
        dx = scratch.site("pinch").xpos - xyz
        dr = scratch.body("link_6").xmat - DOWN
        return np.r_[dx, 0.2 * dr]

    result = least_squares(
        residual, initial, bounds=model.jnt_range[:6].T, max_nfev=60, gtol=1e-10
    )
    if not result.success or np.linalg.norm(result.fun) > 1e-6:
        raise IKError(f"Unreachable target {xyz}")
    return result.x


@dataclass(frozen=True)
class Stage:
    name: str
    xyz: tuple
    joints: np.ndarray
    grip: int
    ticks: int


def plan(model, data):
    """Read ground-truth XY once, before moving. Never alter the live state."""
    scratch = mj.MjData(model)
    x, y = data.body("pin").xpos[:2]
    hx, hy = data.body("socket").xpos[:2]
    above_pick = (x, y, 0.140)
    pick = (x, y, 0.046)
    above_hole = (hx, hy, 0.140)
    insert = (hx, hy, 0.049)
    q_above = solve(model, scratch, above_pick, HIGH)
    q_pick = solve(model, scratch, pick, q_above)
    q_hole = solve(model, scratch, above_hole, q_above)
    q_insert = solve(model, scratch, insert, q_hole)
    return [
        Stage("align", above_pick, q_above, 0, 15),
        Stage("approach", pick, q_pick, 0, 25),
        Stage("grasp", pick, q_pick, 200, 19),
        Stage("lift", above_pick, q_above, 200, 25),
        Stage("transfer", above_hole, q_hole, 200, 33),
        Stage("insert", insert, q_insert, 200, 25),
        Stage("release", insert, q_insert, 0, 19),
        Stage("retreat", above_hole, q_hole, 0, 25),
    ]


def actions(start, stage):
    end = np.r_[stage.joints, stage.grip]
    for i in range(1, stage.ticks + 1):
        u = min(1.0, i / (0.8 * stage.ticks))
        yield start + (end - start) * u * u * (3 - 2 * u)


@dataclass(frozen=True)
class Result:
    seed: int
    x_mm: float
    y_mm: float
    outcome: str
    first_failure: str
    seconds: float
    error_mm: float
    depth_mm: float
    tilt_deg: float
    pinch_error_mm: float
    grasped: bool


def run_expert(model, seed, observe=None):
    """Call observe(data, stage_name, action) immediately BEFORE each action."""
    data = reset(model, seed)
    x, y = data.body("pin").xpos[:2] * 1000
    score = Score()
    failure = ""
    m = measure(data)
    pinch_error = float("nan")
    try:
        stages = plan(model, data)
    except IKError as exc:
        stages = []
        failure = str(exc)

    for stage in stages:
        for action in actions(data.ctrl.copy(), stage):
            if observe is not None:
                observe(data, stage.name, action)
            m = apply_action(model, data, score, action)
            if score.outcome == "timeout" or any(w.number for w in data.warning):
                failure = stage.name + (
                    ":timeout" if score.outcome == "timeout" else ":physics"
                )
                break
        pinch_error = np.linalg.norm(data.site("pinch").xpos - stage.xyz) * 1000
        if failure:
            break
        passed = {
            "align": pinch_error < 1,
            "approach": pinch_error < 1,
            "grasp": m.grasped,
            "lift": score.lifted and m.grasped,
            "transfer": score.lifted and m.grasped and m.error <= 0.005,
            "insert": score.inserted and m.grasped,
            "release": m.released and m.seated,
            "retreat": score.outcome == "success" and m.released and m.seated,
        }
        if not passed[stage.name]:
            failure = stage.name
            break
    if failure and stages:
        print(
            f"{failure}: pinch target={stage.xyz} actual={data.site('pinch').xpos} "
            f"bilateral_contact={m.grasped}"
        )
    return Result(
        seed,
        x,
        y,
        "failed" if failure else score.outcome,
        failure,
        data.time,
        m.error * 1000,
        m.depth * 1000,
        m.tilt,
        pinch_error,
        m.grasped,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--video", action="store_true", help="Record the first seed")
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1:
        parser.error("Expected seed >= 0 and episodes >= 1")
    if not (OUT / "robot.xml").exists():
        parser.error("Run python build_robot.py first")
    model = build_task()
    path = OUT / f"expert_{args.seed}_{args.episodes}.csv"
    wins = 0

    def movie(model, frame):
        return run_expert(model, args.seed, lambda data, stage, action: frame(data))

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=Result.__annotations__)
        writer.writeheader()
        for seed in range(args.seed, args.seed + args.episodes):
            if args.video and seed == args.seed:
                result = record(
                    model,
                    movie,
                    OUT / f"expert_{seed}.mp4",
                    ([0.60, 0, 0.095], 0.74, 166, -38),
                )
            else:
                result = run_expert(model, seed)
            writer.writerow(asdict(result))
            file.flush()
            wins += result.outcome == "success"
            print(
                f"seed={seed} {result.outcome} {result.first_failure} "
                f"error={result.error_mm:.3f} mm depth={result.depth_mm:.2f} mm",
                flush=True,
            )
    print(
        f"Expert success: {wins}/{args.episodes} ({wins / args.episodes:.1%}) | {path}"
    )
    if wins < args.episodes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
