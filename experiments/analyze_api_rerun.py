# -*- coding: utf-8 -*-
"""Post-process the end-to-end API rerun: gate analysis, results update, figure."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    HAS_PLOT = True
except Exception:
    HAS_PLOT = False

from rag.pipeline import RAGPipeline  # noqa: E402
from rag.verification import cross_validated_gate  # noqa: E402

EXP = os.path.join(ROOT, "experiments")
R = json.load(open(os.path.join(EXP, "api_rerun_results.json"), encoding="utf-8"))
M = R["methods"]
pipe = RAGPipeline()
scores = pipe.test_scores
raw_test = pipe.test_raw
n = len(scores)

items = {k: M[k]["items"] for k in ("B0", "B1", "B2old", "B2new", "B3old_Full", "B3new_Full")}
b0 = np.array([it["pred"] for it in items["B0"]])
b1 = np.array([it["pred"] for it in items["B1"]])
b2o = np.array([it["pred"] for it in items["B2old"]])
b2n = np.array([it["pred"] for it in items["B2new"]])
b3n = np.array([it["pred"] for it in items["B3new_Full"]])
b3o = np.array([it["pred"] for it in items["B3old_Full"]])
flag = np.array([it["flag"] for it in items["B3new_Full"]], dtype=bool)
correct = np.array([it["correct"] for it in items["B3new_Full"]], dtype=bool)
support = np.array([it["gold_support"] for it in items["B3new_Full"]], dtype=bool)
gold = np.array(["ABCD"[r["answer"]] for r in pipe.ds.test])

# confidence features (inference-time only)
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
    (b3n == b2n).astype(float), (b3n == b1).astype(float), (b3n == b0).astype(float),
    top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - top[:, 4],
    ent, e5_sorted[:, 0], e5_sorted[:, 0] - e5_sorted[:, 1], stable]).astype(float)
names = ["flag", "b3=b2new", "b3=b1", "b3=b0", "top1", "margin1-2",
         "margin1-5", "entropy", "e5_top1", "e5_margin", "top1_stable"]
gate = {}
for tag, idxs in [("all", list(range(len(names)))),
                  ("no_flag", list(range(1, len(names)))),
                  ("retrieval_only", [4, 5, 6, 7, 8, 9, 10]),
                  ("flag_agreement", [0, 1, 2, 3]),
                  ("flag_only", [0])]:
    gate[tag] = cross_validated_gate(feats, correct, support, feature_idx=idxs,
                                     repeats=10, folds=5, seed=0)

def rule_metrics(sel):
    sel = np.asarray(sel, dtype=bool)
    return dict(coverage=float(sel.mean()),
                answered_accuracy=float((b3n[sel] == gold[sel]).mean()) if sel.any() else 0.0,
                answered_unsupported=float((~support[sel]).mean()) if sel.any() else 1.0,
                full_accuracy=float((((b3n == gold) & sel)).mean()))

rules = {
    "B3new-Full（全答）": rule_metrics(np.ones(n, dtype=bool)),
    "B3new-S（严格拒答）": rule_metrics(~flag),
    "规则R1: 未标记 或 B3=B1=B2new": rule_metrics(~flag | ((b3n == b1) & (b3n == b2n))),
    "规则R2: 未标记 或 B3=B1": rule_metrics(~flag | (b3n == b1)),
    "规则R3: 未标记 或 B3=B2new": rule_metrics(~flag | (b3n == b2n)),
    "规则R4: 未标记 或 B3=B1=B2new=B0": rule_metrics(~flag | ((b3n == b1) & (b3n == b2n) & (b3n == b0))),
}
out = dict(feature_names=names, gate_cv=gate, rules=rules)
with open(os.path.join(EXP, "api_rerun_gate.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

# add compact summary into results.json
summary = dict(meta={k: v for k, v in R["meta"].items() if k != "new_evidence_keys"},
               methods={k: {kk: vv for kk, vv in v.items() if kk != "items"}
                        for k, v in M.items()},
               gate_cv=gate, rules=rules)
rp = os.path.join(EXP, "results.json")
with open(rp, encoding="utf-8") as f:
    res = json.load(f)
res["api_rerun"] = summary
res["human_eval_preliminary_note"] = "人员复核表基于前期缓存系统；端到端重跑后需重新抽样复核最终系统"
with open(rp, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

print("gate cv:")
for k, v in gate.items():
    print(" ", k, {kk: round(vv, 3) for kk, vv in v.items()})
print("rules:")
for k, v in rules.items():
    print(" ", k, {kk: round(vv, 3) for kk, vv in v.items()})

if HAS_PLOT:
    rows = [
        ("B3new-S 拒答", rules["B3new-S（严格拒答）"]["coverage"],
         rules["B3new-S（严格拒答）"]["answered_accuracy"]),
        ("B3new-Full 全答", 1.0, rules["B3new-Full（全答）"]["answered_accuracy"]),
        ("校准门控(全部)", gate["all"]["coverage"], gate["all"]["accuracy"]),
        ("校准门控(无flag)", gate["no_flag"]["coverage"], gate["no_flag"]["accuracy"]),
        ("规则R1", rules["规则R1: 未标记 或 B3=B1=B2new"]["coverage"],
         rules["规则R1: 未标记 或 B3=B1=B2new"]["answered_accuracy"]),
    ]
    x = np.arange(len(rows))
    plt.figure(figsize=(7.5, 4))
    plt.bar(x - 0.2, [r[1] for r in rows], width=0.4, label="覆盖率")
    plt.bar(x + 0.2, [r[2] for r in rows], width=0.4, label="已答准确率")
    for i, r in enumerate(rows):
        plt.text(i - 0.2, r[1] + 0.02, "%.2f" % r[1], ha="center", fontsize=7)
        plt.text(i + 0.2, r[2] + 0.02, "%.3f" % r[2], ha="center", fontsize=7)
    plt.xticks(x, [r[0] for r in rows], rotation=15, fontsize=8)
    plt.ylim(0, 1.15)
    plt.title("选择性作答：覆盖率与已答准确率（端到端重跑）")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(EXP, "figures", "selective_gate.png"), dpi=160)
    plt.close()
