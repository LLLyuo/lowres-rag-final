# -*- coding: utf-8 -*-
"""Generate a 20-item AI-assisted pre-review worksheet plus the answer key.

IMPORTANT: the judgments below are AI-assisted pre-fills, not a substitute for a human
annotator signing off. The author must review/confirm them before they are reported as a
human evaluation.
"""
import csv
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.pipeline import RAGPipeline  # noqa: E402

OUT = os.path.join(ROOT, "experiments")
os.makedirs(OUT, exist_ok=True)
pipe = RAGPipeline()
recs = [pipe.run_index(i) for i in range(100)]
answered = [i for i, r in enumerate(recs) if r["generation"]["b3_s"]["decision"] == "ANSWER"]
abstained = [i for i, r in enumerate(recs) if r["generation"]["b3_s"]["decision"] == "ABSTAIN"]
rng = random.Random(2027)
sample = rng.sample(answered, 10) + rng.sample(abstained, 10)
sample.sort()
path_rows = os.path.join(OUT, "human_eval_sheet.csv")
key_rows = os.path.join(OUT, "human_eval_key.csv")
with open(path_rows, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["题号", "问题(官方英文)", "系统决策(B3-S)", "系统答案", "证据路径Top1",
                "预填:证据是否支持答案(1/0/N/A)", "预填:答案是否正确(1/0/N/A)",
                "预填:拒答是否合理(1/0/N/A)", "预填依据/备注", "复核人签字/日期"])
    for i in sample:
        r = recs[i]
        g = r["generation"]
        ans = g["b3_s"]["answer"]
        ans_text = "" if ans is None else "%s. %s" % (ans, r["options_en"]["ABCD".index(ans)])
        gold = r["gold_letter"]
        b2 = g["b2_new"]
        b3 = g["b3_full"]["pred"]
        flag = g["flag"]
        if ans is not None:
            support = "1" if g["b3_full"]["gold_support"] else "0"
            correct = "1" if g["b3_s"]["correct"] else "0"
            reasonable = "N/A"
            note = "B2new=%s(%s)，B3-Full=%s(%s)，一致性=%s；证据Top1%s金标" % (
                b2, "对" if b2 == gold else "错", b3, "对" if b3 == gold else "错",
                "UNSUPPORTED" if flag else "SUPPORTED",
                "命中" if r["top1_hit"] else "未命中")
        else:
            support = "N/A"
            correct = "N/A"
            # Conservative outcome-based rubric: abstaining is reasonable if the candidate
            # answer that B3-S withheld (B2) was wrong or was judged unsupported.
            b2_supported = bool(g.get("b2_new_gold_support", False))
            if b2 != gold:
                reasonable = "1"
                note = "B2new=%s(错)，B3-S拒答避免了错误候选；B3-Full=%s(%s)" % (
                    b2, b3, "对" if b3 == gold else "错")
            elif not b2_supported:
                reasonable = "1"
                note = "B2new=%s与金标一致，但标准证据核验判为不支持；按证据口径可接受拒答（保守）" % b2
            else:
                reasonable = "0"
                note = "B2new=%s与金标一致且标准证据支持，却被标记并拒答，属误拒；B3-Full=%s(%s)" % (
                    b2, b3, "对" if b3 == gold else "错")
        w.writerow([i + 1, r["question_en"], g["b3_s"]["decision"], ans_text,
                    r["evidence"][0]["title"] if r["evidence"] else "", support, correct,
                    reasonable, note, ""])
with open(key_rows, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["题号", "标准答案", "标准答案文本", "B0", "B1", "B2(旧E5)", "B2new(FS-Cal+A*)",
                "B3-Full预测", "一致性标记",
                "自动核验gold_support", "自动正确性"])
    for i in sample:
        r = recs[i]
        g = r["generation"]
        w.writerow([i + 1, r["gold_letter"], r["gold_text"], g["b0"], g["b1"], g["b2"],
                    g.get("b2_new", g["b2"]), g["b3_full"]["pred"], g["flag"],
                    g["b3_full"]["gold_support"], g["b3_full"]["correct"]])
print("wrote", path_rows, "and", key_rows)
