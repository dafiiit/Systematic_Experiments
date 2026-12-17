"""Example: a small MLP on a synthetic 3-class spiral dataset.

Shows the full sx workflow with very few added lines (marked `# sx`):

    python examples/spirals/train.py                     # one run
    sx run --seeds 5 -- python examples/spirals/train.py # 5 seeds (L2 material)
    sx sweep create examples/spirals/sweep.yaml --run    # hyperparameter sweep
    sx resume run-0001 --set epochs=60                   # continue training
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sx  # sx

HERE = Path(__file__).parent


def make_spirals(path: Path, n_per_class: int = 1000, classes: int = 3, noise: float = 0.55) -> None:
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for c in range(classes):
        r = np.linspace(0.05, 1.0, n_per_class)
        t = np.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + rng.normal(0, noise, n_per_class)
        xs.append(np.stack([r * np.sin(t), r * np.cos(t)], 1))
        ys.append(np.full(n_per_class, c))
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]
    split = int(0.8 * len(x))
    np.savez(path, x_train=x[:split], y_train=y[:split], x_val=x[split:], y_val=y[split:])


class MLP(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float, classes: int = 3):
        super().__init__()
        mods: list[nn.Module] = []
        d = 2
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        mods.append(nn.Linear(d, classes))
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default=None, help="cpu / mps / cuda (default: best available)")
    p.add_argument("--eval", action="store_true", help="measure speed + profile at the end")
    args = p.parse_args()

    data_path = HERE / "spirals.npz"
    if not data_path.exists():
        make_spirals(data_path)

    run = sx.init(config=args, benchmark="spirals-v1", data={"spirals": data_path})  # sx: the one line
    cfg = run.config                                                               # sx: includes sweep overrides
    dev = run.device(cfg.device)                                                   # sx: records the accelerator

    d = np.load(data_path)
    xt, yt = torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
    xv, yv = torch.from_numpy(d["x_val"]).to(dev), torch.from_numpy(d["y_val"]).to(dev)

    model = MLP(cfg.hidden, cfg.layers, cfg.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    start = run.restore(model, opt, sched)                                        # sx: 0, or the step to continue from
    loss_fn = nn.CrossEntropyLoss()
    g = sx.generator(run.seed)

    for epoch in range(start, cfg.epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        total = 0.0
        for i in range(0, len(xt), cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            xb, yb = xt[b].to(dev), yt[b].to(dev)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        train_loss = total / len(xt)
        if not math.isfinite(train_loss):
            raise sx.Diverged(f"loss became {train_loss}")
        model.eval()
        with torch.no_grad():
            logits = model(xv)
            val_loss = loss_fn(logits, yv).item()
            val_acc = (logits.argmax(1) == yv).float().mean().item()
        sx.log({"train/loss": train_loss, "val/loss": val_loss, "val/acc": val_acc, "lr": sched.get_last_lr()[0]}, step=epoch)  # sx
        sx.checkpoint(epoch, model, opt, sched)                                     # sx: retention keeps last 2 + best
        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")
        if sx.should_stop():                                                        # sx: early stopping (overfit / plateau)
            break
    best_epoch = sx.restore_best(model)                                             # sx: weights of the best epoch
    if best_epoch is None:
        best_epoch = cfg.epochs - 1

    if args.eval:
        def quality(predict):
            out = predict(torch.from_numpy(d["x_val"]))
            return {"acc": (out.argmax(1) == torch.from_numpy(d["y_val"])).float().mean().item()}

        example = torch.from_numpy(d["x_val"][:64])
        for runtime, accel in (("torch", "cpu"), ("torch", str(dev)), ("onnxruntime", "cpu")):
            rec = sx.evaluate(model, example, quality=quality, runtime=runtime, device=accel, step=best_epoch,
                              batch_sizes=(1, 64), profile=(runtime == "torch"))
            print(f"eval {rec['id']} [{runtime}/{accel}] acc={rec['quality']['acc']:.4f} p50={rec['speed']['latency_ms_p50']:.3f} ms")
            if runtime == "torch" and accel == str(dev) == "cpu":
                break


if __name__ == "__main__":
    main()
