"""Fit visual behavior cloning from successful HDF5 episodes on CPU or CUDA."""

import argparse
import csv
from copy import deepcopy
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


def load_demos(paths, rng=None):
    demos = {}
    seeds = set()
    for path in sorted(paths):
        seed, image, q, a = read(path, rng)
        seeds.add(seed)
        demos.setdefault(len(a), []).append((image, q, a))
    if not demos or min(map(len, demos.values())) < 2:
        raise ValueError("Collect at least two successes per trajectory length")
    return demos, seeds


def make_batches(demos, lengths, device, net=None):
    if sorted(demos) != lengths:
        raise ValueError("Validation trajectory lengths must match training")
    batches = []
    for r, n in enumerate(lengths):
        imgs, q, y = [
            torch.tensor(np.stack(v), device=device, dtype=torch.float32).transpose(
                0, 1
            )
            for v in zip(*demos[n])
        ]
        b = len(imgs)
        # Pad only the last block. The loss below ignores padded ticks.
        y = (
            F.pad(y, (0, 0, 0, 0, 0, b * CHUNK - n))
            .reshape(b, CHUNK, len(demos[n]), 7)
            .transpose(1, 2)
        )
        if net is not None:
            net.joint_mean[r, :b] = q.mean(1)
            net.offset[r, :b] = y.mean(1)
            net.scale[r, :b] = y.std(1).clamp_min(0.0001)
        batches.append((imgs, q, y))
        print(f"{len(demos[n])} episodes x {n} ticks", flush=True)
    return batches


def objective(net, batches, lengths, device):
    loss = 0
    for r, (imgs, q, y) in enumerate(batches):
        if net.training:
            _, count, variants = imgs.shape[:3]
            choice = torch.randint(variants, (count,), device=device)
            imgs = imgs[:, torch.arange(count, device=device), choice]
        sl = slice(0, len(imgs))
        pred = net(imgs, q, r, sl)
        errors = (pred - y) / net.scale[r, sl, None]
        valid = errors.transpose(1, 2).flatten(0, 1)[: lengths[r]]
        logits = net.gate(net.encoder(imgs[0]))
        labels = torch.full((len(logits),), r, device=device, dtype=torch.long)
        loss = loss + valid.square().mean() + F.cross_entropy(logits, labels)
    return loss


def fit(paths, epochs, device, validation=None):
    demos, seeds = load_demos(paths, np.random.default_rng(42))
    lengths = sorted(demos)
    net = BC(lengths).to(device)
    batches = make_batches(demos, lengths, device, net)
    history = []
    best = float("inf")
    if validation is not None:
        val, val_seeds = load_demos(validation)
        if seeds & val_seeds:
            raise ValueError("Training and validation seeds overlap")
        held = make_batches(val, lengths, device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = objective(net, batches, lengths, device)
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        if validation is not None:
            net.eval()
            with torch.no_grad():
                score = objective(net, held, lengths, device).item()
            if not np.isfinite(score):
                raise RuntimeError("Non-finite validation loss")
            history.append((epoch, loss.item(), score))
            if score < best:
                best = score
                best_epoch = epoch
                state = deepcopy(net.state_dict())
        if epoch % 100 == 0 or epoch in (1, epochs):
            print(
                f"{epoch=} train={loss.item():.6f} best_val={best if history else None}",
                flush=True,
            )
    return {
        "state": state if history else net.state_dict(),
        "epoch": best_epoch if history else epochs,
        "history": history,
        "lengths": lengths,
        "train_seeds": sorted(seeds),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "train")
    p.add_argument(
        "--validation", type=Path, help="Expanded validation directory alongside train"
    )
    p.add_argument("--out", type=Path, default=ROOT / "bc.pt")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    validation = None
    if a.validation:
        from check_split import verify

        root = a.data.resolve().parent
        if a.data.resolve() != root / "train" or a.validation.resolve() != root / "val":
            p.error("Use sibling train and val directories")
        verify(root, True)
        validation = a.validation.glob("*.h5")
    model = fit(a.data.glob("*.h5"), a.epochs, a.device, validation)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    history = model.pop("history")
    if history:
        with a.out.with_suffix(".loss.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["epoch", "train_loss", "validation_loss"])
            writer.writerows(history)
        print("Selected epoch", model["epoch"])
    torch.save(model, a.out)
    print(a.out)
