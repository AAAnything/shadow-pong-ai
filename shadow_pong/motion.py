"""Motion mapping, synthetic training data, and evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def retarget(points, ratio):
    output = points.copy()
    for shoulder, elbow, wrist in [(0, 2, 4), (1, 3, 5)]:
        for joint in [elbow, wrist]:
            output[..., joint, :] = points[..., shoulder, :] + ratio * (points[..., joint, :] - points[..., shoulder, :])
    return output


def synthetic(count, seed):
    rng = np.random.default_rng(seed)
    time = np.arange(8)[None, :] / 7
    points = np.zeros((count, 8, 6, 2), dtype=np.float32)
    points[:, :, 0] = [-.5, 0]
    points[:, :, 1] = [.5, 0]
    for shoulder, elbow, wrist, side in [(0, 2, 4, -1), (1, 3, 5, 1)]:
        angle = rng.uniform(-3, 3, (count, 1)) + time * rng.uniform(-4, 4, (count, 1))
        upper = np.stack([side * np.cos(angle), np.sin(angle)], -1) * .55
        lower = np.stack([side * np.cos(angle + .8), np.sin(angle + .8)], -1) * .5
        points[:, :, elbow] = points[:, :, shoulder] + upper
        points[:, :, wrist] = points[:, :, elbow] + lower
    ratios = rng.uniform(.8, 1.3, (count, 1, 1)).astype(np.float32)
    target = retarget(points, ratios)
    noisy = points + rng.normal(0, .025, points.shape).astype(np.float32)
    inputs = np.concatenate([noisy.reshape(count, 8, 12), np.broadcast_to(ratios.reshape(count, 1, 1), (count, 8, 1))], -1)
    return torch.from_numpy(inputs), torch.from_numpy(target)


class MotionModel(nn.Module):
    def __init__(self, kind="gru"):
        super().__init__()
        self.kind = kind
        self.encoder = nn.GRU(13, 64, batch_first=True) if kind == "gru" else nn.Sequential(nn.Linear(13, 64), nn.ReLU())
        self.head = nn.Linear(64, 12)

    def forward(self, inputs):
        if self.kind == "gru":
            features, _ = self.encoder(inputs)
        else:
            features = self.encoder(inputs)
        return self.head(features).reshape(*inputs.shape[:2], 6, 2)


def loss_function(predicted, target, combined):
    position = (predicted - target).square().mean()
    if not combined:
        return position
    wrist = (predicted[:, :, [4, 5]] - target[:, :, [4, 5]]).square().mean()
    velocity = ((predicted[:, 1:] - predicted[:, :-1]) - (target[:, 1:] - target[:, :-1])).square().mean()
    def lengths(points):
        return torch.stack([(points[:, :, b] - points[:, :, a]).norm(dim=-1) for a, b in [(0, 2), (2, 4), (1, 3), (3, 5)]], -1)
    bone = (lengths(predicted) - lengths(target)).square().mean()
    return position + 2 * wrist + .5 * velocity + .2 * bone


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MotionModel(checkpoint["kind"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--kind", choices=["mlp", "gru"], default="gru")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", default="runs/gru.pt")
    parser.add_argument("--checkpoints", nargs="+", default=[])
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.action == "evaluate":
        x, target = synthetic(256, 44)
        rule = retarget(x[:, :, :12].reshape(256, 8, 6, 2).numpy(), x[:, :1, 12:13].numpy().reshape(256, 1, 1))
        predictions = [("rule", torch.from_numpy(rule))]
        with torch.no_grad():
            for path in args.checkpoints:
                predictions.append((path, load_model(path)(x)))
        for name, predicted in predictions:
            print(json.dumps({"name": name, "dataset": "synthetic_test_seed44", "joint_error": (predicted-target).norm(dim=-1).mean().item(), "wrist_error": (predicted[:, :, [4, 5]]-target[:, :, [4, 5]]).norm(dim=-1).mean().item()}))
        return
    if args.epochs < 1:
        parser.error("epochs must be positive")
    train_x, train_y = synthetic(512, 42)
    val_x, val_y = synthetic(128, 43)
    model = MotionModel(args.kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for indices in torch.randperm(len(train_x)).split(64):
            optimizer.zero_grad()
            loss = loss_function(model(train_x[indices]), train_y[indices], args.combined)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = loss_function(model(val_x), val_y, False).item()
        print(json.dumps({"epoch": epoch + 1, "validation_mse": score}))
        if score < best:
            best = score
            temporary = output.with_suffix(".tmp")
            torch.save({"state": model.state_dict(), "kind": args.kind, "combined": args.combined, "data": "synthetic", "validation_mse": best}, temporary)
            temporary.replace(output)


if __name__ == "__main__":
    main()
