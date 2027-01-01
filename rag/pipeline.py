# -*- coding: utf-8 -*-
"""Integrated offline-replay RAG pipeline: FS-Cal retrieval + evidence search + cached gate."""
import json
import os

import numpy as np

from .calibration import fit_listwise, load_weights, ranking_metrics, retrieval_metrics, save_weights, score_with_weights
from .data import Dataset, ROOT
from .features import BM25, FEATURE_NAMES, per_query_zscore, raw_feature_matrix
from .search import EvidenceGraph, astar_evidence, evidence_seeds, mcts_evidence


class RAGPipeline(object):
    def __init__(self, weights_path=None, graph_k=8):
        self.ds = Dataset()
        self.bm25 = BM25(self.ds.docs_bn())
        self.graph = EvidenceGraph(self.ds.e5_kb_en, k=graph_k)
        self.weights_path = weights_path or os.path.join(ROOT, "experiments", "fs_cal.json")
        self.b3 = {it["id"]: it for it in self.ds.final_by_name("B3_Full_Consistency")["items"]}
        self.raw = {
            "B0": {it["id"]: it for it in self.ds.raw_by_name("B0_LLM_only")["items"]},
            "B1": {it["id"]: it for it in self.ds.raw_by_name("B1_Mono_RAG_BM25")["items"]},
            "B2": {it["id"]: it for it in self.ds.raw_by_name("B2_Bilingual_RAG_E5")["items"]},
        }
        # End-to-end rerun with the new evidence (if available). Falls back to the
        # earlier real API cache when this file is absent.
        self.rerun = {}
        self.rerun_meta = {}
        rerun_path = os.path.join(ROOT, "experiments", "api_rerun_results.json")
        if os.path.exists(rerun_path):
            with open(rerun_path, encoding="utf-8") as f:
                data = json.load(f)
            self.rerun_meta = data.get("meta", {})
            for k, v in data.get("methods", {}).items():
                if "items" in v:
                    self.rerun[k] = {it["id"]: it for it in v["items"]}
        if os.path.exists(self.weights_path):
            self.w = np.array(load_weights(self.weights_path)["weights"], dtype="float32")
        else:
            self.w = None
        self.test_raw = raw_feature_matrix(
            self.ds.e5_test_q, self.ds.e5_test_opts,
            self.bm25.score([r["question"] for r in self.ds.test]),
            self.ds.e5_kb_en, self.ds.e5_kb_bn)
        self.test_scores = (score_with_weights(self.test_raw, self.w)
                            if self.w is not None else None)

    # ------------------------------------------------------------------
    def train(self, epochs=150, lr=0.2, l2=1e-3, seed=0):
        bm = self.bm25.score([r["question"] for r in self.ds.train])
        raw_train = raw_feature_matrix(
            self.ds.e5_train_q, self.ds.e5_train_opts, bm,
            self.ds.e5_kb_en, self.ds.e5_kb_bn)
        w = fit_listwise(per_query_zscore(raw_train), self.ds.gold_indices("train"),
                         epochs=epochs, lr=lr, l2=l2, seed=seed)
        self.w = w
        self.test_scores = score_with_weights(self.test_raw, w)
        return w

    # ------------------------------------------------------------------
    def evaluate_test(self, budget=20, lam=0.3, n_seeds=3, method="astar",
                      n_sim=50):
        scores = self.test_scores
        gold = self.ds.gold_indices("test")
        orders = []
        exp, path_len = [], []
        for i in range(len(self.ds.test)):
            seeds = evidence_seeds(self.test_raw[i], n_seeds)
            if method == "astar":
                r = astar_evidence(scores[i], seeds, self.graph.adj, budget=budget,
                                   lam=lam, k=5)
            else:
                r = mcts_evidence(scores[i], seeds, self.graph.adj, n_sim=n_sim,
                                  seed=1000 + i, k=5)
            sel = r["selected"]
            rest = [j for j in np.argsort(-scores[i]) if j not in set(sel)]
            orders.append(sel + rest)
            exp.append(r["expanded"])
            path_len.append(len(r["path"]))
        m = ranking_metrics(np.asarray(orders), gold)
        m["avg_expansions"] = float(np.mean(exp))
        m["avg_path_len"] = float(np.mean(path_len))
        return m

    # ------------------------------------------------------------------
    def run_index(self, idx, method="astar", n_seeds=3, budget=20, lam=0.3,
                  n_sim=50):
        idx = int(idx) % len(self.ds.test)
        row = self.ds.test[idx]
        tr = self.ds.test_translated[idx]
        official = self.ds.test_en_official[idx] if idx < len(self.ds.test_en_official) else {}
        if self.w is None:
            self.train()
        s = self.test_scores[idx]
        raw_row = self.test_raw[idx]
        seeds = evidence_seeds(raw_row, n_seeds)
        if method == "astar":
            res = astar_evidence(s, seeds, self.graph.adj, budget=budget,
                                 lam=lam, k=3)
            method_label = "A*"
        else:
            res = mcts_evidence(s, seeds, self.graph.adj, n_sim=n_sim,
                                seed=1000 + idx, k=3)
            method_label = "MCTS"
        gold_idx = int(self.ds.gold_indices("test")[idx])
        top = []
        for j in res["selected"]:
            key = self.ds.keys[j]
            top.append(dict(index=int(j), key=key, url=key,
                            title=key.split("/")[-1].replace("_", " "),
                            score=float(s[j]),
                            passage=self.ds.kb_en[key][:520]))
        path = [dict(index=int(j), key=self.ds.keys[j],
                     title=self.ds.keys[j].split("/")[-1].replace("_", " "))
                for j in res["path"]]
        gold_support_ev = (self.rerun["B3new_Full"][row["id"]].get("gold_support")
                           if self.rerun else self.b3[row["id"]].get("gold_support"))
        rec = dict(
            index=idx, id=row["id"], question_bn=row["question"],
            question_en=official.get("question_en", tr.get("question_en", "")),
            options_bn=row["options"],
            options_en=official.get("options_en", tr.get("options_en", [])),
            gold_letter="ABCD"[row["answer"]],
            gold_text=official.get("options_en", tr.get("options_en", row["options"]))[row["answer"]],
            gold_support_gold_evidence=gold_support_ev,
            method=method_label, seeds=seeds, expanded=res["expanded"],
            visited_count=len(res["visited"]), path=path, evidence=top,
            gold_index=gold_idx, top1_hit=bool(top and top[0]["index"] == gold_idx),
            top3_hit=bool(gold_idx in [t["index"] for t in top]),
        )
        if self.rerun:
            b0 = self.rerun["B0"][row["id"]]
            b1 = self.rerun["B1"][row["id"]]
            b2o = self.rerun["B2old"][row["id"]]
            b2n = self.rerun["B2new"][row["id"]]
            b3 = self.rerun["B3new_Full"][row["id"]]
            rec["generation"] = dict(
                cached=True, source="DeepSeek API 同模型端到端重跑",
                model=self.rerun_meta.get("model_returned", ""),
                b0=b0["pred"], b1=b1["pred"], b2=b2o["pred"],
                b2_new=b2n["pred"], b2_new_gold_support=bool(b2n["gold_support"]),
                b3_full=dict(pred=b3["pred"], correct=bool(b3["correct"]),
                             gold_support=bool(b3["gold_support"])),
                flag=bool(b3["flag"]),
                b3_s=dict(decision="ABSTAIN" if b3["flag"] else "ANSWER",
                          answer=None if b3["flag"] else b2n["pred"],
                          correct=None if b3["flag"] else bool(b2n["correct"])),
            )
        else:
            b3 = self.b3[row["id"]]
            rec["generation"] = dict(
                cached=True, source="前期真实 API 调用缓存",
                b0=self.raw["B0"][row["id"]]["pred"],
                b1=self.raw["B1"][row["id"]]["pred"],
                b2=self.raw["B2"][row["id"]]["pred"],
                b2_new=self.raw["B2"][row["id"]]["pred"],
                b2_new_gold_support=bool(b3["gold_support"]),
                b3_full=dict(pred=b3["pred"], correct=bool(b3["correct"]),
                             gold_support=bool(b3["gold_support"])),
                flag=bool(b3["flag"]),
                b3_s=dict(decision="ABSTAIN" if b3["flag"] else "ANSWER",
                          answer=None if b3["flag"] else b3["pred"],
                          correct=None if b3["flag"] else bool(b3["correct"])),
            )
        return rec


def demo_text(rec):
    """Human-readable console rendering used by demo.py and tests."""
    g = rec["generation"]
    lines = []
    lines.append("=" * 78)
    lines.append("问题 %03d | %s" % (rec["index"] + 1, rec["question_en"]))
    lines.append("孟加拉语原题: " + rec["question_bn"][:100])
    for i, opt in enumerate(rec["options_en"]):
        lines.append("  %s. %s" % ("ABCD"[i], opt))
    lines.append("检索与证据路径搜索（%s）" % rec["method"])
    lines.append("  种子数=%d | 扩展节点=%d | 路径=%s" %
                 (len(rec["seeds"]), rec["expanded"],
                  " → ".join(p["title"] for p in rec["path"])))
    for rank, ev in enumerate(rec["evidence"], 1):
        lines.append("  Top%d [%.4f] %s" % (rank, ev["score"], ev["title"]))
        lines.append("      " + ev["passage"][:150].replace("\n", " "))
    lines.append("生成与事实一致性门控（DeepSeek 真实调用；同模型端到端重跑）")
    lines.append("  B0=%s B1=%s B2(旧E5)=%s B2new(FS-Cal+A*)=%s B3-Full=%s | 一致性标记=%s" %
                 (g["b0"], g["b1"], g["b2"], g.get("b2_new", g["b2"]), g["b3_full"]["pred"],
                  "UNSUPPORTED" if g["flag"] else "SUPPORTED"))
    lines.append("  B3-S 决策: %s%s" % (g["b3_s"]["decision"],
                 "" if g["b3_s"]["answer"] is None else
                 " → %s. %s" % (g["b3_s"]["answer"],
                                 rec["options_en"]["ABCD".index(g["b3_s"]["answer"])])))
    lines.append("  （评测信息）标准答案=%s；证据路径Top-3命中=%s" %
                 (rec["gold_letter"], rec["top3_hit"]))
    return "\n".join(lines)
