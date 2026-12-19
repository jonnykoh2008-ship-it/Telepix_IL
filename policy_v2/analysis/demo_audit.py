"""Audit of the v2 demonstrations in build/v2 (train + val).

    MUJOCO_GL=egl python -m policy_v2.analysis.demo_audit

Uses only stored data plus forward kinematics: joint commands, joint states,
true pin pose, stage labels. Writes docs/results/review/v2/demo_audit.json.
"""
import glob
import json
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from pih.sim import world_v2
from pih.sim.peg_task import HALF_HEIGHT, HEIGHT, HOLE_XY

OUT = Path("docs/results/review/v2/demo_audit.json")
model = world_v2.build("P2", "C3")
data = mj.MjData(model)
cam = model.camera("policy").id


def fk(q):
    data.qpos[:6] = q[:6]
    mj.mj_kinematics(model, data)
    return data.site("pinch").xpos.copy(), data.site("pinch").xmat.reshape(3, 3).copy()


def quat_mat(q):
    m = np.zeros(9)
    mj.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def px_per_mm():
    """Image pixels per mm. The policy camera is orthographic: fovy is the view height in metres."""
    assert model.cam_orthographic[cam], "policy camera expected orthographic"
    return 192 / (model.cam_fovy[cam] * 1000)


def episode(f):
    with h5py.File(f) as h:
        act = h["action"][:]; q = h["qpos"][:]; pin = h["diagnostics/pin"][:]
        st = [x.decode() if isinstance(x, bytes) else x for x in h["diagnostics/stage"][:]]
        gap = h["diagnostics/gap_mm"][:]; pose = h.attrs["mode"]
    n = len(st)
    # in-hand pin end (body-fixed end that ends at the bottom), pinch frame
    Rf = quat_mat(pin[-1, 3:]); zf = Rf[:, 2]
    sign = 1 if (pin[-1, :3] + HALF_HEIGHT * zf)[2] < (pin[-1, :3] - HALF_HEIGHT * zf)[2] else -1
    held = [i for i in range(n) if st[i] in ("lift", "turn", "transfer", "hover", "level", "center", "enter", "insert")]
    ends, lows = [], []
    for i in held:
        Rp = quat_mat(pin[i, 3:]); end = pin[i, :3] + sign * HALF_HEIGHT * Rp[:, 2]
        p, R = fk(q[i]); ends.append(R.T @ (end - p) * 1000)
        if st[i] in ("turn", "transfer", "hover"):
            lows.append((end[2] - HEIGHT) * 1000 if np.linalg.norm(end[:2] - HOLE_XY) < 0.045 else np.inf)
    ends = np.array(ends)
    # commanded TCP change during the privileged correction stages
    corr = {}
    for s in ("level", "center", "enter", "insert", "release"):
        idx = [i for i in range(n) if st[i] == s]
        if not idx: continue
        a0 = idx[0] - 1
        p0, R0 = fk(act[a0]); p1, R1 = fk(act[idx[-1]])
        ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
        corr[s] = dict(xy_mm=float(np.linalg.norm((p1 - p0)[:2]) * 1000), z_mm=float((p1 - p0)[2] * 1000), rot_deg=float(ang))
    # command jumps between consecutive ticks (arm joints, rad)
    d = np.abs(np.diff(act[:, :6], axis=0)).max(1)
    jumps = sorted(((float(d[i]), st[i], st[i + 1]) for i in range(n - 1)), reverse=True)[:3]
    # servo tracking error: command vs measured (arm joints)
    track = np.abs(act[:, :6] - q[:, :6]).max(1)
    return dict(file=Path(f).name, pose=pose, ticks=n,
                inhand_drift_mm=float(np.linalg.norm(ends - ends[0], axis=1).max()),
                inhand_at_hover=ends[[k for k, i in enumerate(held) if st[i] == "hover"][0]].tolist(),
                min_clear_over_socket_mm=float(min(lows)) if lows else None,
                corrections=corr, top_jumps=jumps,
                track_max_rad={s: float(track[[i for i in range(n) if st[i] == s]].max()) for s in sorted(set(st))},
                grasp_gap_mm=float(gap[[i for i in range(n) if st[i] == "lift"][-1]]))


def main():
    files = sorted(glob.glob("build/v2/train/*.h5")) + sorted(glob.glob("build/v2/val/*.h5"))
    rows = [episode(f) for f in files]
    ppm = px_per_mm()
    OUT.write_text(json.dumps(dict(px_per_mm_at_hole=ppm, rows=rows), indent=1))
    print(f"camera: {ppm:.2f} px per mm ({1 / ppm:.2f} mm per px), radial gap 0.5 mm = {0.5 * ppm:.2f} px")
    for pose in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == pose]
        dr = np.array([x["inhand_drift_mm"] for x in r]); hv = np.array([x["inhand_at_hover"] for x in r])
        cl = [x["min_clear_over_socket_mm"] for x in r if x["min_clear_over_socket_mm"] is not None]
        gp = np.array([x["grasp_gap_mm"] for x in r])
        print(f"\n{pose} n={len(r)}")
        print(f"  in-hand drift lift..insert: median {np.median(dr):.3f} p95 {np.percentile(dr, 95):.3f} max {dr.max():.3f} mm")
        print(f"  in-hand end at hover: mean {hv.mean(0).round(2)} sd {hv.std(0).round(3)} mm")
        print(f"  min clearance over socket (turn/transfer/hover): min {min(cl):.1f} mm" if cl else "  never over socket")
        print(f"  grasp gap: {gp.min():.2f}..{gp.max():.2f} mm")
        for s in ("level", "center", "enter", "insert", "release"):
            c = [x["corrections"][s] for x in r if s in x["corrections"]]
            if not c: continue
            xy = np.array([y["xy_mm"] for y in c]); rot = np.array([y["rot_deg"] for y in c])
            print(f"  {s:8s} commanded TCP change: XY median {np.median(xy):.3f} p95 {np.percentile(xy, 95):.3f} max {xy.max():.3f} mm, rot median {np.median(rot):.3f} p95 {np.percentile(rot, 95):.3f} deg")
        allj = sorted((j for x in r for j in x["top_jumps"]), reverse=True)
        print("  largest command jumps (rad, from->to):", [(round(a, 3), b, c) for a, b, c in allj[:4]])
        tk = {}
        for x in r:
            for s, v in x["track_max_rad"].items(): tk[s] = max(tk.get(s, 0), v)
        print("  servo tracking max per stage (rad):", {k: round(v, 3) for k, v in sorted(tk.items(), key=lambda z: -z[1])[:5]})


if __name__ == "__main__":
    main()
