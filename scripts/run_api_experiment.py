import json
import os
import pathlib
import re
import time
import urllib.error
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
kb_bn = json.loads((DATA / "kb_bn.json").read_text(encoding="utf-8"))
kb_en = json.loads((DATA / "kb_en.json").read_text(encoding="utf-8"))
bm = np.load(DATA / "test_retrieval_bm25.npy")
e5 = np.load(DATA / "test_retrieval_e5_en.npy")


def chat(prompt, max_tokens=5):
    payload = {"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode())
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def letter(text):
    m = re.search(r"\b([ABCD])\b", text.upper())
    return m.group(1) if m else "?"


def verify(evidence, question, answer):
    prompt = f"""Evidence:
{evidence}

Question: {question}
Proposed answer: {answer}

Is the proposed answer supported by the evidence? Reply with only YES or NO.
Answer:"""
    t = chat(prompt, max_tokens=3).upper()
    if "YES" in t:
        return True
    return False


def question_block(context, r):
    c = f"Context:\n{context}\n\n" if context else ""
    return f"""{c}Question: {r['question']}
A. {r['options'][0]}
B. {r['options'][1]}
C. {r['options'][2]}
D. {r['options'][3]}

Answer with only one letter A, B, C, or D.
Answer:"""


def run_method(name, contexts, consistency=False):
    results = []
    for i, r in enumerate(rows):
        answer = letter(chat(question_block(contexts[i], r)))
        flag = False
        repaired = None
        if consistency:
            supported = verify(contexts[i], r["question"], answer)
            flag = not supported
            if not supported:
                top1 = contexts[i].split("\n\n")[0]
                repaired = letter(chat(question_block(top1, r)))
        final = repaired if (repaired and repaired != "?") else answer
        gold = letter(chat(f"Evidence:\n{r['passage_en']}\n\nQuestion: {r['question']}\nProposed answer: {final}\n\nIs the proposed answer supported by the evidence? Reply with only YES or NO.\nAnswer:", 3))
        gold_support = "YES" in gold
        results.append({"id": r["id"], "pred": final, "raw": answer, "repair": repaired, "flag": flag, "gold_support": gold_support, "correct": final == "ABCD"[r["answer"]]})
        if (i + 1) % 10 == 0:
            print(name, i + 1, flush=True)
    acc = np.mean([x["correct"] for x in results])
    hall = np.mean([not x["gold_support"] for x in results])
    flag = np.mean([x["flag"] for x in results])
    print(name, "acc", acc, "hallucination", hall, "flag", flag, flush=True)
    return {"name": name, "accuracy": float(acc), "hallucination_rate": float(hall), "flag_rate": float(flag), "items": results}


def main():
    b1_contexts = ["\n\n".join(kb_bn[keys[j]] for j in bm[i][:3]) for i in range(len(rows))]
    b2_contexts = ["\n\n".join(kb_en[keys[j]] for j in e5[i][:3]) for i in range(len(rows))]
    out = []
    out.append(run_method("B0_LLM_only", [""] * len(rows)))
    out.append(run_method("B1_Mono_RAG_BM25", b1_contexts))
    out.append(run_method("B2_Bilingual_RAG_E5", b2_contexts))
    out.append(run_method("B3_Full_Consistency", b2_contexts, consistency=True))
    (DATA / "api_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", DATA / "api_results.json")


if __name__ == "__main__":
    main()
