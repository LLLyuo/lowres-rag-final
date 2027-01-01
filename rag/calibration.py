# -*- coding: utf-8 -*-
"""Few-shot feature calibration (FS-Cal) with a listwise linear ranker."""
import json
import os

import numpy as np

from .features import FEATURE_NAMES, per_query_zscore


def retrieval_metrics(scores, gold):
    """scores: (nq, N) larger is better; gold: (nq,) index."""
    scores = np.asarray(scores, dtype="float64")
    order = np.argsort(-scores, axis=1)
    r = np.array([int(np.where(order[i] == gold[i])[0][0]) + 1
                  for i in range(len(gold))], dtype="float64")
    return dict(R1=float(np.mean(r <= 1)), R3=float(np.mean(r <= 3)),
                R5=float(np.mean(r <= 5)), R10=float(np.mean(r <= 10)),
                MRR=float(np.mean(1.0 / r)), n=int(len(gold)))


def ranking_metrics(orders, gold):
    """orders: (nq, N) ranked candidate indices; gold: (nq,) index."""
    orders = np.asarray(orders)
    r = np.array([int(np.where(orders[i] == gold[i])[0][0]) + 1
                  for i in range(len(gold))], dtype="float64")
    return dict(R1=float(np.mean(r <= 1)), R3=float(np.mean(r <= 3)),
                R5=float(np.mean(r <= 5)), R10=float(np.mean(r <= 10)),
                MRR=float(np.mean(1.0 / r)), n=int(len(gold)))


def fit_listwise(z_cal, gold, epochs=150, lr=0.2, l2=1e-3, seed=0):
    """Listwise softmax regression over candidates; returns weights (d,)."""
    z = np.asarray(z_cal, dtype="float32")
    nq, N, d = z.shape
    w = np.zeros(d, dtype="float32")
    rng = np.random.RandomState(seed)
    if seed:
        w = rng.normal(0.0, 1e-3, size=d).astype("float32")
    for _ in range(epochs):
        logits = np.tensordot(z, w, axes=([2], [0]))
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        grad = np.einsum("nq,nqd->d", p, z) - z[np.arange(nq), gold, :].sum(axis=0)
        grad = grad / nq + l2 * w
        w -= lr * grad
    return w


def score_with_weights(raw_feature, weights, calibrate=True):
    x = per_query_zscore(raw_feature) if calibrate else np.asarray(raw_feature, dtype="float32")
    return np.tensordot(x, np.asarray(weights, dtype="float32"), axes=([2], [0]))


def save_weights(path, w, metrics=None, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj = dict(feature_names=FEATURE_NAMES, weights=[float(x) for x in w])
    if metrics is not None:
        obj["metrics"] = metrics
    if extra:
        obj.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_weights(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    return obj
