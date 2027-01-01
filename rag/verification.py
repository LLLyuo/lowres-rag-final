# -*- coding: utf-8 -*-
"""Cached DeepSeek generation/consistency metrics and calibrated selective answering."""
import numpy as np


def cached_generation_metrics(ds):
    """Recompute B0/B1/B2/B3-Full/B3-S from the stored real API outputs."""
    out = {}
    for name in ["B0_LLM_only", "B1_Mono_RAG_BM25", "B2_Bilingual_RAG_E5"]:
        x = ds.final_by_name(name)
        out[name] = dict(accuracy=x["accuracy"], unsupported=x["hallucination_rate"])
    b3 = ds.final_by_name("B3_Full_Consistency")["items"]
    correct = np.array([it["correct"] for it in b3])
    support = np.array([it["gold_support"] for it in b3])
    flag = np.array([it["flag"] for it in b3])
    ans = ~flag
    out["B3_Full_Consistency"] = dict(
        coverage=1.0, accuracy=float(correct.mean()),
        unsupported=float((~support).mean()), flag_rate=float(flag.mean()))
    out["B3_S_Selective"] = dict(
        coverage=float(ans.mean()), answered_accuracy=float(correct[ans].mean()),
        answered_unsupported=float((~support[ans]).mean()),
        full_accuracy_with_abstain_wrong=float((correct & ans).mean()),
        abstain_rate=float(flag.mean()))
    return out


def gate_features(ds, scores, raw_test):
    """Inference-time confidence signals for selective answering (no gold labels)."""
    b3 = ds.final_by_name("B3_Full_Consistency")["items"]
    b3_pred = np.array([it["pred"] for it in b3])
    flag = np.array([it["flag"] for it in b3]).astype(float)
    b0 = np.array([it["pred"] for it in ds.raw_by_name("B0_LLM_only")["items"]])
    b1 = np.array([it["pred"] for it in ds.raw_by_name("B1_Mono_RAG_BM25")["items"]])
    b2 = np.array([it["pred"] for it in ds.raw_by_name("B2_Bilingual_RAG_E5")["items"]])
    order = np.argsort(-scores, axis=1)
    top = np.take_along_axis(scores, order[:, :5], axis=1)
    probs = np.exp((scores - scores.max(axis=1, keepdims=True)) * 5.0)
    probs /= probs.sum(axis=1, keepdims=True)
    ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    e5 = raw_test[:, :, 0]
    e5_sorted = np.sort(e5, axis=1)[:, ::-1]
    stable = (np.argmax(e5, axis=1) == order[:, 0]).astype(float)
    feats = np.column_stack([
        flag.astype(float),
        (b3_pred == b2).astype(float), (b3_pred == b1).astype(float),
        (b3_pred == b0).astype(float),
        top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - top[:, 4],
        ent, e5_sorted[:, 0], e5_sorted[:, 0] - e5_sorted[:, 1], stable,
    ]).astype(float)
    names = ["flag", "b3=b2", "b3=b1", "b3=b0", "top1", "margin1-2",
             "margin1-5", "entropy", "e5_top1", "e5_margin", "top1_stable"]
    correct = np.array([it["correct"] for it in b3])
    support = np.array([it["gold_support"] for it in b3])
    return feats, names, correct, support


def _fit_logreg(X, y, lr=0.1, epochs=2000, l2=0.01):
    X1 = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(X1.shape[1])
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(X1 @ w, -30, 30)))
        grad = X1.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0.0]
        w -= lr * grad
    return w


def _predict(X, w):
    X1 = np.column_stack([X, np.ones(len(X))])
    return 1.0 / (1.0 + np.exp(-np.clip(X1 @ w, -30, 30)))


def cross_validated_gate(feats, correct, support, feature_idx=None, repeats=10,
                         folds=5, seed=0, target_precision=0.95):
    """Repeated stratified 5-fold CV; threshold selected on training folds only."""
    feats = np.asarray(feats, dtype=float)
    if feature_idx is not None:
        feats = feats[:, feature_idx]
    correct = np.asarray(correct, dtype=float)
    support = np.asarray(support, dtype=bool)
    n = len(correct)
    pos = np.where(correct > 0.5)[0]
    neg = np.where(correct <= 0.5)[0]
    rows = []
    for rep in range(repeats):
        rng = np.random.RandomState(seed + rep)
        p = pos.copy(); q = neg.copy()
        rng.shuffle(p); rng.shuffle(q)
        fold_id = np.empty(n, dtype=int)
        for k, i in enumerate(p):
            fold_id[i] = k % folds
        for k, i in enumerate(q):
            fold_id[i] = k % folds
        covs, accs, unsups, fulls = [], [], [], []
        for k in range(folds):
            te = np.where(fold_id == k)[0]
            tr = np.where(fold_id != k)[0]
            mu = feats[tr].mean(axis=0)
            sd = feats[tr].std(axis=0) + 1e-8
            Xn = (feats - mu) / sd
            w = _fit_logreg(Xn[tr], correct[tr])
            p_tr = _predict(Xn[tr], w)
            p_te = _predict(Xn[te], w)
            best_th, best_cov = 1.0, -1.0
            for th in np.r_[0.0, np.sort(np.unique(np.round(p_tr, 4))), 1.0]:
                sel = p_tr >= th
                if sel.sum() == 0:
                    continue
                if correct[tr][sel].mean() >= target_precision and sel.mean() > best_cov:
                    best_cov = sel.mean()
                    best_th = float(th)
            sel = p_te >= best_th
            covs.append(sel.mean())
            accs.append(correct[te][sel].mean() if sel.sum() else 0.0)
            unsups.append((~support[te][sel]).mean() if sel.sum() else 1.0)
            fulls.append(float((sel & (correct[te] > 0.5)).mean()))
        rows.append(dict(coverage=float(np.mean(covs)), accuracy=float(np.mean(accs)),
                         unsupported=float(np.mean(unsups)), full_accuracy=float(np.mean(fulls))))
    out = {}
    for key in ("coverage", "accuracy", "unsupported", "full_accuracy"):
        vals = [r[key] for r in rows]
        out[key] = float(np.mean(vals))
        out[key + "_std"] = float(np.std(vals))
    return out


def simple_selective_rules(ds):
    """Interpretable comparison rules (no training)."""
    b3 = ds.final_by_name("B3_Full_Consistency")["items"]
    b3p = np.array([it["pred"] for it in b3])
    flag = np.array([it["flag"] for it in b3])
    correct = np.array([it["correct"] for it in b3])
    support = np.array([it["gold_support"] for it in b3])
    b0 = np.array([it["pred"] for it in ds.raw_by_name("B0_LLM_only")["items"]])
    b1 = np.array([it["pred"] for it in ds.raw_by_name("B1_Mono_RAG_BM25")["items"]])
    b2 = np.array([it["pred"] for it in ds.raw_by_name("B2_Bilingual_RAG_E5")["items"]])
    policies = {
        "B3-S (拒答全部被标记样本)": ~flag,
        "规则R1: 未标记 或 B3=B1=B2": ~flag | ((b3p == b1) & (b3p == b2)),
        "规则R2: 未标记 或 B3=B1": ~flag | (b3p == b1),
        "规则R3: 未标记 或 B3=B2": ~flag | (b3p == b2),
        "规则R4: 未标记 或 B3=B1=B2=B0": ~flag | ((b3p == b1) & (b3p == b2) & (b3p == b0)),
    }
    out = {}
    for name, sel in policies.items():
        out[name] = dict(coverage=float(sel.mean()),
                         answered_accuracy=float(correct[sel].mean()),
                         answered_unsupported=float((~support[sel]).mean()),
                         full_accuracy=float((correct & sel).mean()))
    return out
