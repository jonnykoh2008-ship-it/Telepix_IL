"""Fit visual behavior cloning from successful HDF5 episodes on CPU or CUDA."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from augmentation import augment_rgb
from dataset import CHUNK, ROOT
from peg_task import CONTROL_HZ, RADIUS
from policy import BC, pool


def read(path, rng=None):
    with h5py.File(path, "r") as f:
        if (f.attrs["chunk"], f.attrs["hz"], f.attrs["radius"], f.attrs["camera"]) != (
            CHUNK,
            CONTROL_HZ,
            RADIUS,
            "policy",
        ):
            raise ValueError(f"Incompatible experiment: {path}")
        actions = f["action"][:]
        ticks = np.arange(0, len(actions), CHUNK)
        np.testing.assert_array_equal(f["rgb_tick"][:], ticks)
        np.testing.assert_allclose(f["time"][:], np.arange(len(actions)) / CONTROL_HZ)
        rgb = f["rgb"][:]
        if rng is None:
            images = np.stack([pool(frame) for frame in rgb])
        else:
            # Cache compact pooled features, never the full augmented dataset.
            images = np.stack(
                [
                    np.stack([pool(frame) for frame in augment_rgb(rgb, rng)])
                    for _ in range(4)
                ],
                axis=1,
            )
        q = f["qpos"][:][ticks]
        if (
            len(images) != len(ticks)
            or not np.isfinite(q).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid episode: {path}")
        return int(f.attrs["seed"]), images, q, actions


def fit(paths, epochs, device):
    rng = np.random.default_rng(42)
    demos = {}
    seeds = set()
    for path in sorted(paths):
        seed, image, q, a = read(path, rng)
        seeds.add(seed)
        demos.setdefault(len(a), []).append((image, q, a))
    if not demos or min(map(len, demos.values())) < 2:
        raise ValueError("Collect at least two successes per trajectory length")
    lengths = sorted(demos)
    net = BC(lengths).to(device)
    batches = []
    for r, n in enumerate(lengths):
        imgs, q, y = [
            torch.tensor(np.stack(v), device=device, dtype=torch.float32).transpose(
                0, 1
            )
            for v in zip(*demos[n])
        ]
        b = len(imgs)
        net.joint_mean[r, :b] = q.mean(1)
        # Pad only the last block. The loss below ignores padded ticks.
        y = (
            F.pad(y, (0, 0, 0, 0, 0, b * CHUNK - n))
            .reshape(b, CHUNK, len(demos[n]), 7)
            .transpose(1, 2)
        )
        net.offset[r, :b] = y.mean(1)
        net.scale[r, :b] = y.std(1).clamp_min(0.0001)
        batches.append((imgs, q, y))
        print(f"{len(demos[n])} episodes x {n} ticks", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for epoch in range(epochs):
        opt.zero_grad()
        loss = 0
        for r, (bank, q, y) in enumerate(batches):
            _, count, variants = bank.shape[:3]
            choice = torch.randint(variants, (count,), device=device)
            imgs = bank[:, torch.arange(count, device=device), choice]
            sl = slice(0, len(imgs))
            pred = net(imgs, q, r, sl)
            errors = (pred - y) / net.scale[r, sl, None]
            valid = errors.transpose(1, 2).flatten(0, 1)[: lengths[r]]
            logits = net.gate(net.encoder(imgs[0]))
            labels = torch.full((len(logits),), r, device=device, dtype=torch.long)
            loss = loss + valid.square().mean() + F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
        if (epoch + 1) % 100 == 0 or epoch in (0, epochs - 1):
            print(f"epoch={epoch + 1} normalized_loss={loss.item():.6f}", flush=True)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    return {
        "state": net.cpu().state_dict(),
        "lengths": lengths,
        "train_seeds": sorted(seeds),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "train")
    p.add_argument("--out", type=Path, default=ROOT / "bc.pt")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = fit(a.data.glob("*.h5"), a.epochs, a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, a.out)
    print(a.out)
