"""Train and evaluate FM-FieldONet on two-dimensional cylinder flow."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import FMFieldONet

DATA = Path(__file__).resolve().parent / "data"
PAST, FUTURE = 80, 20


def forecast(history, times, source):
    """Frozen Chronos-2 forecasts at the sensors, one series per location and variable."""
    if source is None:
        with np.load(DATA / "cylinder_chronos.npz", allow_pickle=False) as cache:
            return torch.from_numpy(cache["pred"])

    import pandas as pd
    from chronos import Chronos2Pipeline

    step_ns = round(np.median(np.diff(times.numpy().astype(float))) * 1e9)
    dates = pd.date_range("2000-01-01", periods=PAST, freq=pd.Timedelta(step_ns, unit="ns"))
    ids = [f"sensor{i:03d}_{c}" for i in range(history.shape[1]) for c in "uvp"]
    frame = pd.DataFrame(
        {
            "id": np.repeat(ids, PAST),
            "timestamp": np.tile(dates, len(ids)),
            "target": history.numpy().transpose(1, 2, 0).reshape(-1),
        }
    )
    pipeline = Chronos2Pipeline.from_pretrained(source, device_map="cpu")
    out = pipeline.predict_df(
        frame,
        prediction_length=FUTURE,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    median = out.pivot(index="timestamp", columns="id", values="0.5")[ids]
    return torch.tensor(median.to_numpy(), dtype=torch.float32).reshape(FUTURE, -1, 3)


def points(xy, times):
    """All (x, y, t) queries, in time-major order."""
    return torch.cat([xy.repeat(len(times), 1), times.repeat_interleave(len(xy))[:, None]], dim=1)


def flow_loss(net, tokens, count):
    """Momentum and continuity residuals over the complete time interval."""
    columns = [torch.rand(count, 1, device=net.xy.device) for _ in range(3)]
    q = (torch.cat(columns, dim=1) * net.span + net.lower).requires_grad_()
    u, v, p = net(q, tokens).unbind(dim=1)

    def grad(value):
        return torch.autograd.grad(value.sum(), q, create_graph=True)[0].unbind(dim=1)

    ux, uy, ut = grad(u)
    vx, vy, vt = grad(v)
    px, py, _ = grad(p)
    ru = ut + u * ux + v * uy + px - (1.0 / 3900) * (grad(ux)[0] + grad(uy)[1])
    rv = vt + u * vx + v * vy + py - (1.0 / 3900) * (grad(vx)[0] + grad(vy)[1])
    return ru.square().mean() + rv.square().mean() + (ux + vy).square().mean()


@torch.no_grad()
def evaluate(net, history, xy, times, target):
    net.eval()
    tokens = net.encode(history)
    query = points(xy, times)
    pred = torch.cat([net(q.to(history.device), tokens).cpu() for q in query.split(4096)])
    truth = target.reshape(-1, 3)
    error = pred - truth
    # Score each variable separately, then average the three errors.
    rl2 = torch.stack(
        [e.contiguous().norm() / (y.contiguous().norm() + 1e-8) for e, y in zip(error.T, truth.T)]
    )
    mae = sum(e.abs().mean().item() for e in error.T) / 3
    return mae, rl2


def train(net, xy, times, history, prior, validation, full):
    # Only the first 80 frames of sensor observations define the scaling and encoder input.
    device = net.xy.device
    mu = history.flatten(0, 1).mean(0).to(device)
    sd = history.flatten(0, 1).std(0).clamp_min(1e-6).to(device)
    weights = torch.ones(PAST + FUTURE, len(xy))
    weights[PAST:] = 0.5
    targets = torch.cat([history, prior]).reshape(-1, 3)
    dataset = TensorDataset(points(xy, times), targets, weights.reshape(-1, 1))
    loader = DataLoader(dataset, batch_size=4096, shuffle=True)
    history = history.to(device)
    epochs, collocation = (50000, 20000) if full else (10, 64)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_mae, stale = float("inf"), 0
    for epoch in range(1, epochs + 1):
        net.train()
        for query, target, weight in loader:
            optimizer.zero_grad(set_to_none=True)
            tokens = net.encode(history)
            pred = net(query.to(device), tokens)
            diff = (pred - mu) / sd - (target.to(device) - mu) / sd
            fit = (weight.to(device) * diff.square()).mean()
            loss = 2 * fit + flow_loss(net, tokens, collocation)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            mae, _ = evaluate(net, history, *validation)
            print(f"Epoch {epoch:5d}  loss {loss.item():.6f}  historical MAE {mae:.6f}", flush=True)
            if not np.isfinite(mae):
                raise FloatingPointError("Non-finite validation error")
            if mae < best_mae:
                best_mae, stale = mae, 0
                best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
                if stale == 20:
                    break
    net.load_state_dict(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Use the full training budget and query grid"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--chronos-model", help="Optional Chronos-2 directory or model ID")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(DATA / "cylinder.npz", allow_pickle=False) as data:
        xy = torch.from_numpy(data["sensor_coords"])
        times = torch.from_numpy(data["timestamps"])
        history = torch.cat(
            [torch.from_numpy(data["sensor_" + k][:PAST]) for k in ("velocity", "pressure")], dim=2
        )
        selected = (
            slice(None)
            if args.full
            else np.linspace(0, len(data["probe_coords"]) - 1, 128, dtype=int)
        )
        probes = torch.from_numpy(data["probe_coords"][selected])
        truth = torch.cat(
            [torch.from_numpy(data["probe_" + k][:, selected]) for k in ("velocity", "pressure")],
            dim=2,
        )

    prior = forecast(history, times, args.chronos_model)
    if prior.shape != (FUTURE, len(xy), 3) or not torch.isfinite(prior).all():
        raise ValueError("Invalid Chronos-2 forecast")
    torch.manual_seed(args.seed)
    net = FMFieldONet(xy, times).to(args.device)
    mode = "Full training" if args.full else "Short demo"
    print(f"{mode} | {len(xy)} sensors | {len(probes)} query locations | seed {args.seed}")
    validation = probes, times[:PAST], truth[:PAST]
    train(net, xy, times, history, prior, validation, args.full)
    for label, section in [("Reconstruction", slice(0, PAST)), ("Forecast", slice(PAST, None))]:
        mae, rl2 = evaluate(net, history.to(args.device), probes, times[section], truth[section])
        if not torch.isfinite(rl2).all():
            raise FloatingPointError("Non-finite relative L2 error")
        scores = ", ".join(f"{v:.6f}" for v in rl2)
        print(f"{label}  MAE {mae:.6f}  RL2 {rl2.mean():.6f}  (u, v, p) {scores}")


if __name__ == "__main__":
    main()
