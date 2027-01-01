# -*- coding: utf-8 -*-
"""Full reproducible experiments for the low-resource RAG final paper."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except Exception:
    HAS_PLOT = False

from rag.data import Dataset  # noqa: E402
from rag.features import BM25, FEATURE_NAMES, per_query_zscore, raw_feature_matrix  # noqa: E402
from rag.calibration import (fit_listwise, ranking_metrics, retrieval_metrics,  # noqa: E402
                             save_weights, score_with_weights)
from rag.search import (EvidenceGraph, astar_evidence, evidence_seeds,  # noqa: E402
                        mcts_evidence, seeds_only)
from rag.verification import (cached_generation_metrics, cross_validated_gate,  # noqa: E402
                              gate_features, simple_selective_rules)
from rag.pipeline import RAGPipeline  # noqa: E402

EXP = os.path.join(ROOT, "experiments")
FIG = os.path.join(EXP, "figures")
os.makedirs(FIG, exist_ok=True)
if HAS_PLOT:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def r4(x):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
            for k, v in x.items()}


def eval_search(scores, raw, gold, adj, method="astar", budget=20, lam=0.3,
                n_seeds=3, n_sim=50):
    orders, exp, plen = [], [], []
    for i in range(len(gold)):
        seeds = evidence_seeds(raw[i], n_seeds)
        if method == "seeds_only":
            order, e = seeds_only(scores[i], seeds)
            pathlen = 1
        elif method == "astar":
            r = astar_evidence(scores[i], seeds, adj, budget=budget, lam=lam, k=5)
            sel = r["selected"]
            rest = [int(j) for j in np.argsort(-scores[i]) if int(j) not in set(sel)]
            order = sel + rest
            e = r["expanded"]
            pathlen = len(r["path"])
        elif method == "mcts":
            r = mcts_evidence(scores[i], seeds, adj, n_sim=n_sim, seed=1000 + i, k=5)
            sel = r["selected"]
            rest = [int(j) for j in np.argsort(-scores[i]) if int(j) not in set(sel)]
            order = sel + rest
            e = r["expanded"]
            pathlen = len(r["path"])
        else:
            raise ValueError(method)
        orders.append(order)
        exp.append(e)
        plen.append(pathlen)
    m = ranking_metrics(np.array(orders), gold)
    m["avg_expansions"] = float(np.mean(exp))
    m["avg_path_len"] = float(np.mean(plen))
    return m


def main():
    t0 = time.time()
    ds = Dataset()
    bm = BM25(ds.docs_bn())
    raw_train = raw_feature_matrix(
        ds.e5_train_q, ds.e5_train_opts,
        bm.score([r["question"] for r in ds.train]), ds.e5_kb_en, ds.e5_kb_bn)
    raw_val = raw_feature_matrix(
        ds.e5_val_q, ds.e5_val_opts,
        bm.score([r["question"] for r in ds.val]), ds.e5_kb_en, ds.e5_kb_bn)
    raw_test = raw_feature_matrix(
        ds.e5_test_q, ds.e5_test_opts,
        bm.score([r["question"] for r in ds.test]), ds.e5_kb_en, ds.e5_kb_bn)
    gold_tr, gold_val, gold_te = (ds.gold_indices("train"), ds.gold_indices("val"),
                                  ds.gold_indices("test"))
    z_train, z_val, z_test = per_query_zscore(raw_train), per_query_zscore(raw_val), per_query_zscore(raw_test)
    print("features ready %.1fs" % (time.time() - t0))

    # ---------------- 1. retrieval baselines ----------------
    baselines = {
        "BM25（孟加拉语词法）": retrieval_metrics(raw_test[:, :, 4], gold_te),
        "E5（英文证据，原方案）": retrieval_metrics(raw_test[:, :, 0], gold_te),
        "E5（孟加拉语证据）": retrieval_metrics(raw_test[:, :, 1], gold_te),
    }
    # un-calibrated fusion: same listwise learner but raw features
    w_raw = fit_listwise(raw_train, gold_tr, epochs=150, lr=0.2, l2=1e-3, seed=0)
    baselines["多视图直接融合（未校准）"] = retrieval_metrics(
        score_with_weights(raw_test, w_raw, calibrate=False), gold_te)
    # FS-Cal final
    w_fs = fit_listwise(z_train, gold_tr, epochs=150, lr=0.2, l2=1e-3, seed=0)
    s_val = score_with_weights(raw_val, w_fs)
    s_test = score_with_weights(raw_test, w_fs)
    baselines["FS-Cal（本文）"] = retrieval_metrics(s_test, gold_te)
    save_weights(os.path.join(EXP, "fs_cal.json"), w_fs,
                 metrics=dict(val=retrieval_metrics(s_val, gold_val),
                              test=retrieval_metrics(s_test, gold_te)),
                 extra=dict(train_epochs=150, lr=0.2, l2=1e-3, seed=0,
                            support_size=len(gold_tr)))
    print("baselines", {k: (round(v["R1"], 3), round(v["R3"], 3)) for k, v in baselines.items()})

    # ---------------- 2. FS-Cal feature ablation ----------------
    ablation = []
    feature_sets = [
        ("E5-en only", [0]),
        ("E5-bn only", [1]),
        ("BM25 only", [4]),
        ("E5-en + E5-bn", [0, 1]),
        ("E5-en + E5-bn + BM25", [0, 1, 4]),
        ("+ option-max", [0, 1, 2]),
        ("+ BM25 + option-mean + option-max", [0, 1, 2, 3, 4]),
    ]
    for name, sub in feature_sets:
        w = fit_listwise(z_train[:, :, sub], gold_tr, epochs=150, lr=0.2,
                         l2=1e-3, seed=0)
        mt = retrieval_metrics(score_with_weights(raw_test[:, :, sub], w), gold_te)
        ablation.append(dict(name=name, features=[FEATURE_NAMES[j] for j in sub],
                             weights=[float(x) for x in w], test=mt))
    print("ablation done")

    # ---------------- 3. few-shot support-size curve ----------------
    curve = []
    rng = np.random.RandomState(2026)
    l2_grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    for n in (10, 20, 40, 80, 160, 288):
        repeats = 1 if n == 288 else 5
        results = []
        chosen_l2 = []
        for rep in range(repeats):
            idx = np.arange(288) if n == 288 else rng.choice(288, size=n, replace=False)
            best = None
            for l2 in l2_grid:
                w = fit_listwise(z_train[idx], gold_tr[idx], epochs=150, lr=0.2,
                                 l2=l2, seed=rep)
                mv = retrieval_metrics(score_with_weights(raw_val, w), gold_val)
                if best is None or mv["MRR"] > best[0]:
                    best = (mv["MRR"], l2, w)
            _, l2, w = best
            mt = retrieval_metrics(score_with_weights(raw_test, w), gold_te)
            results.append(mt)
            chosen_l2.append(l2)
        row = dict(n=n, repeats=repeats, l2_mode=chosen_l2[0])
        for key in ("R1", "R3", "MRR"):
            vals = [r[key] for r in results]
            row[key + "_mean"] = float(np.mean(vals))
            row[key + "_std"] = float(np.std(vals))
        curve.append(row)
        print("curve n", n, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "l2_mode"})

    # ---------------- 4. evidence path search ----------------
    adj = EvidenceGraph(ds.e5_kb_en, k=8).adj
    search = {}
    search["seeds_only_n3"] = dict(
        val=r4(eval_search(s_val, raw_val, gold_val, adj, "seeds_only", n_seeds=3)),
        test=r4(eval_search(s_test, raw_test, gold_te, adj, "seeds_only", n_seeds=3)))
    search["global_fs_cal"] = dict(
        val=r4(retrieval_metrics(s_val, gold_val)), test=r4(retrieval_metrics(s_test, gold_te)))
    grid = []
    best_cfg, best_mrr = None, -1
    for lam in (0.1, 0.3, 0.6):
        for budget in (5, 10, 20, 30):
            mv = eval_search(s_val, raw_val, gold_val, adj, "astar", budget=budget, lam=lam)
            mt = eval_search(s_test, raw_test, gold_te, adj, "astar", budget=budget, lam=lam)
            row = dict(lam=lam, budget=budget, val=r4(mv), test=r4(mt))
            grid.append(row)
            if mv["MRR"] > best_mrr:
                best_mrr = mv["MRR"]; best_cfg = dict(lam=lam, budget=budget)
    search["astar_grid"] = grid
    search["astar_selected"] = dict(config=best_cfg,
        val=r4(eval_search(s_val, raw_val, gold_val, adj, "astar", **best_cfg)),
        test=r4(eval_search(s_test, raw_test, gold_te, adj, "astar", **best_cfg)))
    # MCTS at three simulation budgets on test
    mcts_rows = []
    for nsim in (20, 50, 100):
        mt = eval_search(s_test, raw_test, gold_te, adj, "mcts", n_sim=nsim)
        mcts_rows.append(dict(n_sim=nsim, test=r4(mt)))
    search["mcts"] = mcts_rows
    print("search done; A* selected", best_cfg,
          {k: round(v, 3) for k, v in search["astar_selected"]["test"].items() if isinstance(v, float)})

    # per-query A* hit details for paper and app
    astar_hit = []
    for i in range(100):
        seeds = evidence_seeds(raw_test[i], 3)
        r = astar_evidence(s_test[i], seeds, adj, budget=best_cfg["budget"],
                           lam=best_cfg["lam"], k=3)
        astar_hit.append(int(gold_te[i] in r["selected"][:3]))
    astar_hit = np.array(astar_hit)
    old_hit3 = np.array([int(gold_te[i] in ds.retrieval_e5_en[i, :3]) for i in range(100)])
    old_hit1 = np.array([int(gold_te[i] == ds.retrieval_e5_en[i, 0]) for i in range(100)])
    new_hit1 = np.array([int(gold_te[i] == int(np.argmax(s_test[i]))) for i in range(100)])
    hits = dict(
        old_e5_r1=int(old_hit1.sum()), old_e5_r3=int(old_hit3.sum()),
        new_fs_r1=int(new_hit1.sum()), new_astar_r3=int(astar_hit.sum()),
        old_r3_miss=int((1 - old_hit3).sum()),
        old_miss_now_hit=int(((1 - old_hit3) * astar_hit).sum()),
        old_r1_miss_now_r1=int(((1 - old_hit1) * new_hit1).sum()),
        both_r3_hit=int((old_hit3 * astar_hit).sum()))

    # ---------------- 5. cached generation + selective gate ----------------
    generation = cached_generation_metrics(ds)
    rules = simple_selective_rules(ds)
    feats, names, correct, support = gate_features(ds, s_test, raw_test)
    gate = {}
    for tag, idxs in [("all", list(range(len(names)))),
                      ("no_flag", list(range(1, len(names)))),
                      ("retrieval_only", [4, 5, 6, 7, 8, 9, 10]),
                      ("flag_agreement", [0, 1, 2, 3]),
                      ("flag_only", [0])]:
        gate[tag] = cross_validated_gate(feats, correct, support, feature_idx=idxs,
                                         repeats=10, folds=5, seed=0)
    print("generation", {k: round(v, 3) if isinstance(v, float) else v for k, v in generation.items()})
    print("gate", {k: (round(v["coverage"], 3), round(v["accuracy"], 3),
                       round(v["full_accuracy"], 3)) for k, v in gate.items()})

    results = dict(
        meta=dict(entities=None, n_train=len(ds.train), n_val=len(ds.val),
                  n_test=len(ds.test), kb=len(ds.keys), languages="Bengali query / English evidence",
                  llm="DeepSeek-chat cached real API outputs", embedder="multilingual-e5-small",
                  feature_names=FEATURE_NAMES,
                  fs_weights=[float(x) for x in w_fs],
                  elapsed=round(time.time() - t0, 1)),
        baselines={k: r4(v) for k, v in baselines.items()},
        ablation=ablation, fewshot_curve=curve, search=search,
        hit_analysis=hits, generation=generation, gate_cv=gate,
        simple_rules=rules,
    )
    with open(os.path.join(EXP, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    if HAS_PLOT:
        plot_retrieval(baselines)
        plot_ablation(ablation)
        plot_curve(curve)
        plot_search(search)
        plot_gate(generation, gate, rules)
    write_summary(results)
    print("done %.1fs ->" % (time.time() - t0), os.path.join(EXP, "results.json"))


# ------------------------------ plots ------------------------------
def plot_retrieval(baselines):
    names = list(baselines)
    x = np.arange(len(names))
    plt.figure(figsize=(8, 4))
    for off, key, lab in [(-0.25, "R1", "R@1"), (0.0, "R3", "R@3"), (0.25, "MRR", "MRR")]:
        vals = [baselines[n][key] for n in names]
        plt.bar(x + off, vals, width=0.24, label=lab)
    plt.xticks(x, names, rotation=18, fontsize=8)
    plt.ylim(0, 1.02)
    plt.ylabel("分数")
    plt.title("检索层对比（Belebele 孟加拉语测试集，100 题）")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "retrieval_compare.png"), dpi=160)
    plt.close()


def plot_ablation(ablation):
    names = [a["name"] for a in ablation]
    x = np.arange(len(names))
    plt.figure(figsize=(8.5, 4.2))
    plt.bar(x - 0.2, [a["test"]["R1"] for a in ablation], width=0.4, label="R@1")
    plt.bar(x + 0.2, [a["test"]["R3"] for a in ablation], width=0.4, label="R@3")
    plt.xticks(x, names, rotation=22, ha="right", fontsize=8)
    plt.ylim(0, 1.02)
    plt.ylabel("分数")
    plt.title("FS-Cal 特征消融（测试集）")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fs_ablation.png"), dpi=160)
    plt.close()


def plot_curve(curve):
    ns = [r["n"] for r in curve]
    plt.figure(figsize=(6.5, 3.8))
    for key, marker in [("R1", "o"), ("R3", "s")]:
        val = [r[key + "_mean"] for r in curve]
        sd = [r[key + "_std"] for r in curve]
        plt.errorbar(ns, val, yerr=sd, marker=marker, capsize=3, label=key.replace("R", "R@"))
    plt.xscale("log")
    plt.xticks(ns, [str(n) for n in ns])
    plt.ylim(0.5, 1.02)
    plt.xlabel("训练支撑样本数 n")
    plt.ylabel("测试集检索分数")
    plt.title("FS-Cal 少样本学习曲线（重复采样均值±标准差）")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fewshot_curve.png"), dpi=160)
    plt.close()


def plot_search(search):
    rows = [
        ("种子排序", search["seeds_only_n3"]["test"]),
        ("A* 证据搜索", search["astar_selected"]["test"]),
        ("MCTS 证据搜索", search["mcts"][1]["test"]),
        ("FS-Cal 全排序", search["global_fs_cal"]["test"]),
    ]
    names = [r[0] for r in rows]
    x = np.arange(len(names))
    plt.figure(figsize=(7.5, 4))
    plt.bar(x - 0.2, [r[1]["R1"] for r in rows], width=0.4, label="R@1")
    plt.bar(x + 0.2, [r[1]["R3"] for r in rows], width=0.4, label="R@3")
    for i, r in enumerate(rows):
        plt.text(i, 1.01, "MRR=%.3f" % r[1]["MRR"], ha="center", fontsize=8)
    plt.xticks(x, names, fontsize=9)
    plt.ylim(0, 1.08)
    plt.ylabel("分数")
    plt.title("证据路径搜索与全排序检索的对比（测试集）")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "search_compare.png"), dpi=160)
    plt.close()


def plot_gate(generation, gate, rules):
    rows = [
        ("B3-S 拒答", generation["B3_S_Selective"]["coverage"],
         generation["B3_S_Selective"]["answered_accuracy"]),
        ("B3-Full 全答", 1.0, generation["B3_Full_Consistency"]["accuracy"]),
        ("校准门控(全部)", gate["all"]["coverage"], gate["all"]["accuracy"]),
        ("校准门控(无flag)", gate["no_flag"]["coverage"], gate["no_flag"]["accuracy"]),
        ("规则R1", rules["规则R1: 未标记 或 B3=B1=B2"]["coverage"],
         rules["规则R1: 未标记 或 B3=B1=B2"]["answered_accuracy"]),
    ]
    names = [r[0] for r in rows]
    x = np.arange(len(names))
    plt.figure(figsize=(7.5, 4))
    plt.bar(x - 0.2, [r[1] for r in rows], width=0.4, label="覆盖率")
    plt.bar(x + 0.2, [r[2] for r in rows], width=0.4, label="已答准确率")
    for i, r in enumerate(rows):
        plt.text(i - 0.2, r[1] + 0.02, "%.2f" % r[1], ha="center", fontsize=7)
        plt.text(i + 0.2, r[2] + 0.02, "%.3f" % r[2], ha="center", fontsize=7)
    plt.xticks(x, names, rotation=15, fontsize=8)
    plt.ylim(0, 1.15)
    plt.title("选择性作答：覆盖率与已答准确率")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "selective_gate.png"), dpi=160)
    plt.close()


def write_summary(res):
    L = []
    L.append("# 低资源语言 RAG 期末项目 · 结果摘要")
    L.append("")
    L.append("- 数据：Belebele 孟加拉语，%d 训练 / %d 验证 / %d 测试，知识库 %d 篇证据；生成与校验复用 DeepSeek 真实 API 缓存输出。"
             % (res["meta"]["n_train"], res["meta"]["n_val"], res["meta"]["n_test"], res["meta"]["kb"]))
    L.append("- FS-Cal 权重：" + ", ".join("%s=%.3f" % (n, v) for n, v in zip(res["meta"]["feature_names"], res["meta"]["fs_weights"])))
    L.append("")
    L.append("## 检索层")
    L.append("| 方法 | R@1 | R@3 | R@5 | MRR |")
    L.append("|---|---:|---:|---:|---:|")
    for k, v in res["baselines"].items():
        L.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (k, v["R1"], v["R3"], v["R5"], v["MRR"]))
    L.append("")
    L.append("## 证据路径搜索（测试集）")
    for key, label in [("seeds_only_n3", "种子排序"), ("global_fs_cal", "FS-Cal 全排序")]:
        v = res["search"][key]["test"] if "test" in res["search"][key] else res["search"][key]
        L.append("- %s：R@1=%.3f, R@3=%.3f, MRR=%.3f" % (label, v["R1"], v["R3"], v["MRR"]))
    v = res["search"]["astar_selected"]["test"]
    L.append("- A*（预算 %d, λ=%.1f）：R@1=%.3f, R@3=%.3f, MRR=%.3f, 平均扩展=%.1f"
             % (res["search"]["astar_selected"]["config"]["budget"], res["search"]["astar_selected"]["config"]["lam"], v["R1"], v["R3"], v["MRR"], v["avg_expansions"]))
    for r in res["search"]["mcts"]:
        v = r["test"]
        L.append("- MCTS（模拟 %d 次）：R@1=%.3f, R@3=%.3f, MRR=%.3f" % (r["n_sim"], v["R1"], v["R3"], v["MRR"]))
    L.append("")
    L.append("## 少样本学习曲线（测试集）")
    for r in res["fewshot_curve"]:
        L.append("- n=%d：R@1=%.3f±%.3f, R@3=%.3f±%.3f, MRR=%.3f±%.3f" % (r["n"], r["R1_mean"], r["R1_std"], r["R3_mean"], r["R3_std"], r["MRR_mean"], r["MRR_std"]))
    L.append("")
    L.append("## 生成与事实一致性（DeepSeek 真实 API 结果）")
    for k in ["B0_LLM_only", "B1_Mono_RAG_BM25", "B2_Bilingual_RAG_E5", "B3_Full_Consistency"]:
        v = res["generation"][k]
        L.append("- %s：准确率 %.3f，证据不支持率 %.3f" % (k, v["accuracy"], v["unsupported"]))
    v = res["generation"]["B3_S_Selective"]
    L.append("- B3-S：覆盖率 %.3f，已答准确率 %.3f，已答证据不支持率 %.3f，拒答记错全量准确率 %.3f" % (v["coverage"], v["answered_accuracy"], v["answered_unsupported"], v["full_accuracy_with_abstain_wrong"]))
    L.append("")
    L.append("## 校准门控（重复 5 折交叉验证，10 次）")
    for k, v in res["gate_cv"].items():
        L.append("- %s：覆盖率 %.3f±%.3f，已答准确率 %.3f±%.3f，不支持率 %.3f±%.3f，全量准确率 %.3f±%.3f" % (k, v["coverage"], v["coverage_std"], v["accuracy"], v["accuracy_std"], v["unsupported"], v["unsupported_std"], v["full_accuracy"], v["full_accuracy_std"]))
    L.append("")
    L.append("## 原 E5 Top-3 漏检题的恢复")
    h = res["hit_analysis"]
    L.append("- 原 E5 R@1=%d → FS-Cal R@1=%d；原 E5 R@3=%d → A* R@3=%d；原漏检 %d 题中新命中 %d 题。" % (h["old_e5_r1"], h["new_fs_r1"], h["old_e5_r3"], h["new_astar_r3"], h["old_r3_miss"], h["old_miss_now_hit"]))
    with open(os.path.join(EXP, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
