# Copyright 2026 The MLR authors. Extracted and adapted under Apache-2.0.

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MISS(nn.Module):
    def __init__(self, dense_dim, buckets, heads):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n + 1, 6) for n in buckets)
        self.path = nn.Embedding(4, 4)
        self.net = nn.Sequential(
            nn.Linear(6 * len(buckets) + dense_dim + 4, 192), nn.ReLU(),
            nn.LayerNorm(192), nn.Dropout(0.1), nn.Linear(192, 96),
            nn.ReLU(), nn.Dropout(0.1), nn.Linear(96, heads))
        self.synth = nn.Sequential(nn.Linear(2 * heads, 32), nn.ReLU(), nn.Linear(32, heads))

    def logits(self, dense, categorical, path):
        fields = [emb(categorical[:, j]) for j, emb in enumerate(self.emb)]
        return self.net(torch.cat(fields + [dense, self.path(path)], dim=1))

    def combine(self, logits):
        p = logits.sigmoid()
        norm = p / p.sum(1, keepdim=True).clamp_min(1e-6)
        weights = self.synth(torch.cat([p, norm], dim=1)).softmax(1)
        return (p * weights).sum(1)

    def forward(self, dense, categorical, path):
        return self.combine(self.logits(dense, categorical, path))

    def optimizers(self, lr):
        body = [p for name, p in self.named_parameters() if not name.startswith("synth.")]
        return (torch.optim.AdamW(body, lr=lr, weight_decay=1e-5),
                torch.optim.AdamW(self.synth.parameters(), lr=lr, weight_decay=1e-5))


def update(model, optimizers, dense, categorical, labels, *, head=None, replay=False, lr_scale=1.0):
    if replay and head is not None:
        raise ValueError("Mature targets supervise the synthesized probability")
    if not len(labels):
        return
    if dense.shape[:2] != (len(labels), 4) or categorical.shape[:2] != dense.shape[:2]:
        raise ValueError("Expected four aligned views per event")
    body, synth = optimizers
    active = (body, synth) if replay else ((body,) if head is not None else (synth,))
    model.train(head is not None)
    model.synth.train(not replay and head is None)
    path = torch.arange(4, device=dense.device).repeat(len(labels))
    logits = model.logits(dense.flatten(0, 1), categorical.flatten(0, 1), path)
    target = labels.float()[:, None].expand(-1, 4)
    if head is not None:
        terms = F.binary_cross_entropy_with_logits(logits[:, head].reshape(-1, 4), target, reduction="none")
    else:
        p = model.combine(logits if replay else logits.detach()).reshape(-1, 4)
        terms = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), target, reduction="none")
    loss = terms.mean(0).mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    rates = [(g, g["lr"]) for opt in active for g in opt.param_groups]
    try:
        if replay:
            for group, lr in rates:
                group["lr"] = lr * lr_scale
        for opt in active:
            opt.step()
    finally:
        for group, lr in rates:
            group["lr"] = lr
    return loss.detach()


def _replay_rows(times, start, now, horizon, bounds, recent, fraction, batch, rng):
    a, b = bounds
    cutoff = now - horizon
    lo = times.searchsorted(max(start, cutoff - recent))
    hi = times.searchsorted(cutoff, side="right")
    n = round(batch * fraction) if hi > lo else 0
    rows = a + rng.choice(b - a, batch - n, replace=False)
    if n:
        rows = np.concatenate([rows, lo + rng.choice(hi - lo, n, replace=n > hi - lo)])
    rng.shuffle(rows)
    return rows


def online(model, optimizers, views, times, outcomes, windows, *, start, intervals,
           batch, replay_batch, anchor, recent, fraction, q, steps, lr_scale, seed, interval=1,
           pretrain_end=None):
    if (len(windows) == 0 or len(windows) != model.net[-1].out_features or min(windows) <= 0
            or np.any(np.diff(windows) <= 0)):
        raise ValueError("Use one strictly increasing positive window per head")
    if (min(batch, replay_batch, anchor, recent, q, steps, lr_scale, intervals, interval) <= 0
            or not 0 <= fraction <= 1):
        raise ValueError("Invalid replay schedule")
    if (times.shape != outcomes.shape or times.ndim != 1 or not np.isfinite(times).all()
            or np.any(times[1:] < times[:-1]) or np.isnan(outcomes).any() or np.any(outcomes < times)):
        raise ValueError("Expected sorted event times and aligned outcomes, with +inf for no outcome")
    horizon = windows[-1]
    first, last = times.searchsorted([start, start + intervals * interval])
    left, right = times.searchsorted([max(0, start - horizon - anchor), start - horizon])
    if right - left < replay_batch:
        raise ValueError("The fixed anchor must contain at least one full replay batch")
    reserve = None if pretrain_end is None else first - times.searchsorted(pretrain_end)
    if reserve is not None and reserve < replay_batch:
        raise ValueError("Reference sampler requires a full pre-stream batch")
    ordinary = np.random.default_rng(seed + 40)
    sampler = np.random.default_rng(seed + 91733)
    predictions = np.empty((last - first, 4), dtype=np.float32)
    observed = np.flatnonzero((times >= start) & (outcomes <= times + horizon))
    observed = observed[np.argsort(outcomes[observed], kind="stable")]
    arrival_times = outcomes[observed]

    def train(rows, labels, head=None):
        order = ordinary.permutation(len(rows))
        for i in range(0, len(rows), batch):
            ids = order[i:i + batch]
            x, c = views(rows[ids])
            y = torch.as_tensor(labels[ids], device=x.device)
            update(model, optimizers, x, c, y, head=head)

    for tau in range(intervals):
        t = start + tau * interval

        def due(wait):
            a, b = times.searchsorted([max(start, t - wait), t + interval - wait])
            return np.arange(a, b)

        model.eval()
        current = due(0)
        with torch.no_grad():
            for i in range(0, len(current), batch):
                ids = current[i:i + batch]
                x, c = views(ids)
                path = torch.arange(4, device=x.device).repeat(len(ids))
                p = model(x.flatten(0, 1), c.flatten(0, 1), path)
                predictions[ids - first] = p.reshape(-1, 4).cpu().numpy()

        a, b = arrival_times.searchsorted([t, t + interval])
        hits = observed[a:b]
        for k, w in enumerate(windows):
            rows = due(w)
            on_time = outcomes[rows] <= times[rows] + w
            late = hits[outcomes[hits] > times[hits] + w]
            train(np.r_[rows, late], np.r_[on_time, np.ones(len(late))], head=k)
        negatives = rows[~on_time]
        train(np.r_[hits, negatives], np.r_[np.ones(len(hits)), np.zeros(len(negatives))])

        if reserve is not None:
            ordinary.choice(reserve, replay_batch, replace=False)

        if tau % q == 0:
            for _ in range(steps):
                ids = _replay_rows(times, start, t, horizon, (left, right), recent,
                                   fraction, replay_batch, sampler)
                x, c = views(ids)
                y = torch.as_tensor(outcomes[ids] <= times[ids] + horizon, device=x.device)
                update(model, optimizers, x, c, y, replay=True, lr_scale=lr_scale)
    return predictions, model.eval()
