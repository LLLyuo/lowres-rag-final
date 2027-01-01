import json
import os
import pathlib
import re
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
if not KEY:
    raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")
URL = "https://api.deepseek.com/chat/completions"
rows = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
keys = json.loads((DATA / "kb_keys.json").read_text(encoding="utf-8"))
kb_en = json.loads((DATA / "kb_en.json").read_text(encoding="utf-8"))
e5 = np.load(DATA / "test_retrieval_e5_en.npy")
raw = {x["name"]: x for x in json.loads((DATA / "api_results.json").read_text(encoding="utf-8"))}


def chat(prompt, max_tokens=5):
    payload = {"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())["choices"][0]["message"]["content"]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def option_text(r, letter):
    if letter in "ABCD":
        return r["options"]["ABCD".index(letter)]
    return ""


def verify(evidence, r, pred):
    prompt = f"""Evidence:
{evidence}

Question: {r['question']}
Proposed answer: {pred}. {option_text(r, pred)}

Is the proposed answer supported by the evidence? Reply with only YES or NO.
Answer:"""
    return "YES" in chat(prompt, 3).upper()


def letter(text):
    m = re.search(r"\b([ABCD])\b", text.upper())
    return m.group(1) if m else "?"


def answer_with(context, r):
    prompt = f"""Context:
{context}

Question: {r['question']}
A. {r['options'][0]}
B. {r['options'][1]}
C. {r['options'][2]}
D. {r['options'][3]}

Answer with only one letter A, B, C, or D.
Answer:"""
    return letter(chat(prompt))


def main():
    out = []
    for name in ("B0_LLM_only", "B1_Mono_RAG_BM25", "B2_Bilingual_RAG_E5"):
        items = raw[name]["items"]
        new_items = []
        for i, it in enumerate(items):
            pred = it["pred"]
            supp = verify(rows[i]["passage_en"], rows[i], pred) if pred in "ABCD" else False
            new_items.append({"id": it["id"], "pred": pred, "correct": pred == "ABCD"[rows[i]["answer"]], "gold_support": supp})
            if (i + 1) % 10 == 0:
                print(name, i + 1, flush=True)
        acc = np.mean([x["correct"] for x in new_items])
        hall = np.mean([not x["gold_support"] for x in new_items])
        print(name, "acc", acc, "hallucination", hall, flush=True)
        out.append({"name": name, "accuracy": float(acc), "hallucination_rate": float(hall), "items": new_items})

    # B3: B2 answer -> consistency check on retrieved top-3 -> repair with top-1 if unsupported.
    b2 = raw["B2_Bilingual_RAG_E5"]["items"]
    new_items = []
    for i, it in enumerate(b2):
        r = rows[i]
        context = "\n\n".join(kb_en[keys[j]] for j in e5[i][:3])
        pred = it["pred"]
        support = verify(context, r, pred)
        flag = not support
        if flag:
            top1 = kb_en[keys[e5[i][0]]]
            repaired = answer_with(top1, r)
            if repaired in "ABCD":
                pred = repaired
        gold = verify(r["passage_en"], r, pred) if pred in "ABCD" else False
        new_items.append({"id": it["id"], "pred": pred, "correct": pred == "ABCD"[r["answer"]], "flag": flag, "gold_support": gold})
        if (i + 1) % 10 == 0:
            print("B3", i + 1, flush=True)
    acc = np.mean([x["correct"] for x in new_items])
    hall = np.mean([not x["gold_support"] for x in new_items])
    flag = np.mean([x["flag"] for x in new_items])
    print("B3_Full", "acc", acc, "hallucination", hall, "flag", flag, flush=True)
    out.append({"name": "B3_Full_Consistency", "accuracy": float(acc), "hallucination_rate": float(hall), "flag_rate": float(flag), "items": new_items})
    (DATA / "api_results_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
