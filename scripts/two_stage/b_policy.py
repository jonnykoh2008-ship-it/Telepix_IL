"""B: contact ACT trained on the expert's contact phase after A's hand-off.

    python -m scripts.two_stage.b_policy train --out build/two_stage/B/act_b.pt
    MUJOCO_GL=egl python -m scripts.two_stage.b_policy eval     # repo weights policy_v2/weights/two_stage_{A,B}.pt

Inputs (all available on the real cell): joint state, measured pinch pose
relative to the hand-off, the motor-effort wrench estimate relative to its
value at the hand-off, 24-tick (0.96 s) force and motion history sampled every
3 ticks, and the pose class A chose. No clock, no expert phase, no truth.
Output: 5 Cartesian increments (symlog, 0.2 mm / 0.002 rad) + grip (/200).
Execution: predict every tick, use the newest first action.
Structure: the PhaseACT CVAE + transformer from search_policy.py with a single
action head (no phase heads, phase clock or blind pass). Phase / recovery
sub-stage is an auxiliary classification target only.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

CHUNK = 5
HIST, STRIDE = 24, 3
NH = HIST // STRIDE
S_P, S_R = 0.0002, 0.002
OUT = 7
DIM = 7 + 3 + 6 + 6 + NH * 6 + NH * 3 + 1


def symlog(x, s):
    return np.sign(x) * np.log1p(np.abs(x) / s)


def symexp(y, s):
    return np.sign(y) * s * np.expm1(np.abs(y))


def features(qpos, pinch, wrench, h, t, lying):
    """Tick t of an episode whose B segment starts at h (history clamps at h)."""
    idx = np.clip(np.arange(t - HIST + STRIDE, t + 1, STRIDE), h, None)
    dw = wrench[idx] - wrench[h]
    dp = (pinch[idx, :3] - pinch[t, :3]) * 1000
    return np.concatenate([qpos[t], (pinch[t, :3] - pinch[h, :3]) * 1000 / 10, pinch[t, 3:],
                           (wrench[t] - wrench[h]) / 5, dw.ravel() / 5, dp.ravel(), [float(lying)]])


def act_target(cart):
    return np.concatenate([symlog(cart[:, :3], S_P), symlog(cart[:, 3:6], S_R), cart[:, 6:7] / 200], 1)


class Normalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, x):
        self.mean.copy_(torch.as_tensor(x.mean(0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(x.std(0), 1e-3), dtype=torch.float32))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-8, 8)


class ContactACT(nn.Module):
    def __init__(self, n_aux, d=64, latent=16):
        super().__init__()
        self.norm = Normalizer(DIM)
        self.latent = latent
        a, b = 7 + 3 + 6 + 1, 6 + NH * 6
        self.sl = slice(0, 16)
        self.tok_state = nn.Linear(a, d)
        self.tok_force = nn.Linear(b, d)
        self.tok_motion = nn.Linear(NH * 3, d)
        self.tok_z = nn.Linear(latent, d)
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(5, d) * 0.02)
        mk = lambda n: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), n)
        self.encoder = mk(2)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), 2)
        self.queries = nn.Parameter(torch.randn(CHUNK, d) * 0.02)
        self.post_act = nn.Linear(OUT, d)
        self.post_state = nn.Linear(DIM, d)
        self.posterior = mk(1)
        self.post_pos = nn.Parameter(torch.randn(CHUNK + 2, d) * 0.02)
        self.stats = nn.Linear(d, 2 * latent)
        self.action = nn.Linear(d, OUT)
        self.aux = nn.Linear(d, n_aux)

    def split(self, p):
        state = torch.cat([p[:, :16], p[:, -1:]], 1)
        force = p[:, 16:16 + 6 + NH * 6]
        motion = p[:, 16 + 6 + NH * 6:-1]
        return state, force, motion

    def forward(self, x, target=None):
        n = x.shape[0]
        p = self.norm(x)
        kl = x.new_zeros(())
        if target is not None:
            toks = torch.cat([self.cls.expand(n, 1, -1), self.post_state(p)[:, None], self.post_act(target)], 1) + self.post_pos
            mu, logvar = self.stats(self.posterior(toks)[:, 0]).chunk(2, -1)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            z = x.new_zeros(n, self.latent)
        s, f, m = self.split(p)
        mem = self.encoder(torch.stack([self.tok_state(s), self.tok_force(f), self.tok_motion(m),
                                        self.tok_z(z), self.cls.expand(n, -1)], 1) + self.pos)
        out = self.decoder(self.queries.expand(n, -1, -1), mem)
        return self.action(out), self.aux(mem[:, -1]), kl


def load_split(pattern, aux_names=None):
    X, Y, M, A, W, ep = [], [], [], [], [], []
    names = dict(aux_names or {})
    files = sorted(glob.glob(pattern))
    for f in files:
        with h5py.File(f) as h:
            if h.attrs["outcome"] != "success":
                continue
            hnd = int(h.attrs["handoff_tick"])
            q, pin, w, cart = h["qpos"][:], h["pinch"][:], h["wrench"][:], h["cart"][:]
            ph = [a.decode() + "/" + b.decode() for a, b in zip(h["phase"][:], h["sub"][:])]
            lying = h.attrs["mode"] == "lying"
            n = len(cart)
            tgt = act_target(cart)
            grip = cart[:, 6]
            change = np.flatnonzero(np.diff(grip) != 0) + 1
            for t in range(hnd, n):
                X.append(features(q, pin, w, hnd, t, lying))
                y = np.zeros((CHUNK, OUT)); m = np.zeros(CHUNK)
                k = min(CHUNK, n - t)
                y[:k], m[:k] = tgt[t:t + k], 1
                Y.append(y); M.append(m)
                if ph[t] not in names:
                    if aux_names is not None:
                        names[ph[t]] = names.get("other", 0)
                    else:
                        names[ph[t]] = len(names)
                A.append(names[ph[t]])
                near = len(change) and np.min(np.abs(change - t)) <= 5
                W.append(1.0 if not ph[t].endswith("/") else 0.0)  # recovery tick flag
                ep.append(len(ep) and 0)
    return (np.array(X, np.float32), np.array(Y, np.float32), np.array(M, np.float32),
            np.array(A), np.array(W, np.float32)), names


def gripper_weight(Y):
    """Extra weight near the opening (where the demonstrated grip command changes)."""
    g = Y[:, :, 6]
    return 1.0 + 4.0 * (np.abs(np.diff(g, axis=1, prepend=g[:, :1])) > 0.01).any(1)


def train(a):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    t0 = time.time()
    (X, Y, M, A, R), names = load_split("build/two_stage/B/train/*.h5")
    (Xv, Yv, Mv, Av, _), _ = load_split("build/two_stage/B/val/*.h5", names)
    print(f"train ticks {len(X)} (recovery {int(R.sum())}), val {len(Xv)}, aux {len(names)}, load {time.time() - t0:.0f}s")
    gw = gripper_weight(Y)
    # Event-balanced sampling: recovery ticks get ~25 % of each batch.
    p = np.where(R > 0, 0.25 / max(R.sum(), 1), 0.75 / max((R == 0).sum(), 1))
    p /= p.sum()
    net = ContactACT(len(names))
    net.norm.fit(X)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    Xt, Yt, Mt, At, Gt = map(torch.as_tensor, (X, Y, M, A, gw))
    Xvt, Yvt, Mvt = map(torch.as_tensor, (Xv, Yv, Mv))
    best, log = 1e9, []
    for step in range(1, a.steps + 1):
        net.train()
        i = torch.as_tensor(rng.choice(len(X), a.batch, p=p))
        x = Xt[i].clone()
        x[:, 16:16 + 6 + NH * 6] += 0.25 * torch.randn_like(x[:, 16:16 + 6 + NH * 6])  # ~1.25 N
        pred, aux, kl = net(x, Yt[i])
        per = F.smooth_l1_loss(pred, Yt[i], reduction="none", beta=0.1)
        per[..., 6] *= Gt[i][:, None].float() * 3
        act = (per.mean(-1) * Mt[i]).sum() / Mt[i].sum()
        loss = act + 0.1 * kl + 0.2 * F.cross_entropy(aux, At[i])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                j = torch.arange(0, len(Xv), max(1, len(Xv) // 8000))
                pv, _, _ = net(Xvt[j])
                v = ((F.smooth_l1_loss(pv, Yvt[j], reduction="none", beta=0.1).mean(-1) * Mvt[j]).sum() / Mvt[j].sum()).item()
            log.append((step, float(act), v))
            print(step, f"{act.item():.4f}", f"val {v:.4f}", f"{time.time() - t0:.0f}s", flush=True)
            if v < best:
                best = v
                torch.save({"state": net.state_dict(), "aux": names, "step": step, "val": v}, a.out)
    json.dump(log, open(Path(a.out).with_suffix(".log.json"), "w"))
    print("best val", best)


# ------------------------------------------------------------------ rollout

def evaluate(a):
    import csv
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from scripts.two_stage import collect as C
    jobs = [(s, xy, m, tuple(off)) for s, xy in C.positions("val")[: a.limit or None]
            for m in C.MODES for off in ([(0.0, 0.0)] if not a.socket else a.socket)]
    t0 = time.time()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_einit, initargs=(a.a, a.b)) as ex:
        rows = list(ex.map(_episode, jobs, chunksize=2))
    out = Path(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for m in C.MODES:
        rs = [r for r in rows if r["pose"] == m]
        ok = [r for r in rs if r["outcome"] == "success"]
        print(m, f"{len(ok)}/{len(rs)}", "12s", sum(float(r["seconds"]) <= 12 for r in ok),
              {k: sum(r["failure"] == k for r in rs if r["outcome"] != "success") for k in {r["failure"] for r in rs if r["outcome"] != "success"}})
    print(f"{len(rows)} in {time.time() - t0:.0f}s -> {out}")


_e = {}


def _einit(a_path, b_path):
    from scripts.two_stage import collect as C
    C.init(a_path)
    ck = torch.load(b_path, weights_only=False)
    net = ContactACT(len(ck["aux"]))
    net.load_state_dict(ck["state"])
    _e.update(b=net.eval(), aux={v: k for k, v in ck["aux"].items()})
    torch.set_num_threads(1)


def _episode(job):
    from dataclasses import asdict
    from pih.expert import expert_search as es
    from pih.learning.policy import Controller
    from pih.sim import peg_task
    from scripts.two_stage import collect as C
    seed, xy, mode, off = job
    model = C.setup(xy, off)
    stats = {"aux": {}, "grip_open_t": None}

    def free(arm):
        ctl = Controller(C._s["a"])
        while True:
            try:
                cmds = ctl.predict(C.render(arm.data), arm.data.qpos[:7].copy())
            except StopIteration:
                break
            for c in cmds:
                arm.phase = "A"
                arm.joints(c[:6], float(c[6]))
                if arm.done:
                    return "A:timeout"
        if not arm.last.grasped:
            return "A:lost_grip"
        lying = ctl.route == 1
        Q, P, W = [], [], []
        h = 0
        grip = 200.0
        while not arm.done and arm.score.outcome == "running":
            pm, Rm = arm.measured()
            Q.append(arm.data.qpos[:7].copy()); P.append(np.r_[pm, Rm[:, :2].T.ravel()]); W.append(arm.wrench.copy())
            t = len(Q) - 1
            x = features(np.array(Q), np.array(P), np.array(W), h, t, lying)
            with torch.no_grad():
                y, aux, _ = _e["b"](torch.as_tensor(x[None], dtype=torch.float32))
            y = y[0, 0].numpy()
            name = _e["aux"][int(aux.argmax())]
            stats["aux"][name] = stats["aux"].get(name, 0) + 1
            dp = symexp(y[:3], S_P); dr = symexp(y[3:6], S_R)
            grip = float(np.clip(y[6] * 200, 0, 255))
            if grip < 100 and stats["grip_open_t"] is None:
                stats["grip_open_t"] = float(arm.data.time)
            arm.phase = "B"
            try:
                arm.pose(pm + dp, Rotation.from_rotvec(dr).as_matrix() @ Rm, grip)
            except es.IKError:
                return "B:ik"
        return "B:end"

    r = es.run(model, seed, mode=mode, cfg=es.Config(), free=free)
    peg_task.HOLE_XY = C.HOLE0
    row = asdict(r)
    row.pop("phase_ticks")
    row.update(socket=C.tag_of(off), grip_open_t=stats["grip_open_t"],
               aux_top=max(stats["aux"], key=stats["aux"].get) if stats["aux"] else "")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("train", "eval"))
    ap.add_argument("--out", default="build/two_stage/B/act_b.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--a", default="policy_v2/weights/two_stage_A.pt")
    ap.add_argument("--b", default="policy_v2/weights/two_stage_B.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--socket", type=lambda s: [tuple(float(v) for v in o.split(",")) for o in s.split(";")], default=None)
    ap.add_argument("--csv", default="docs/results/two_stage/step3/eval_val.csv")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
