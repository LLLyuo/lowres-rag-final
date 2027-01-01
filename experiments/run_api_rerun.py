# -*- coding: utf-8 -*-
"""End-to-end DeepSeek rerun: compare original E5 Top-3 with FS-Cal+A* Top-3.

The API key is read from DEEPSEEK_API_KEY or --key-file. It is never written to cache/results.
All API responses are cached by hash of (model, prompt, max_tokens) in experiments/api_rerun_cache.json.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.data import Dataset  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.features import BM25  # noqa: E402

EXP = os.path.join(ROOT, "experiments")
CACHE_PATH = os.path.join(EXP, "api_rerun_cache.json")
MODEL = "deepseek-chat"
URL = "https://api.deepseek.com/chat/completions"


def letter(text):
    m = re.search(r"\b([ABCD])\b", str(text).upper())
    return m.group(1) if m else "?"


def question_block(context, r):
    c = "Context:\n%s\n\n" % context if context else ""
    return (c + "Question: %s\nA. %s\nB. %s\nC. %s\nD. %s\n\n"
           "Answer with only one letter A, B, C, or D.\nAnswer:" %
           (r["question"], r["options"][0], r["options"][1], r["options"][2], r["options"][3]))


def option_text(r, pred):
    if pred in "ABCD":
        return r["options"]["ABCD".index(pred)]
    return ""


def verify_prompt(evidence, r, pred):
    return ("Evidence:\n%s\n\nQuestion: %s\nProposed answer: %s. %s\n\n"
            "Is the proposed answer supported by the evidence? Reply with only YES or NO.\nAnswer:" %
            (evidence, r["question"], pred, option_text(r, pred)))


class Client(object):
    def __init__(self, key, cache_path=CACHE_PATH, workers=4):
        self.key = key
        self.cache_path = cache_path
        self.lock = threading.Lock()
        self.workers = workers
        self.cache = {}
        self.usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, calls=0)
        self.model_returned = ""
        if os.path.exists(cache_path):
            try:
                self.cache = json.load(open(cache_path, encoding="utf-8"))
            except Exception:
                self.cache = {}

    def _key(self, prompt, max_tokens):
        return hashlib.sha256(("%s|%s|%s" % (MODEL, max_tokens, prompt)).encode("utf-8")).hexdigest()

    def _save(self):
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False)
        os.replace(tmp, self.cache_path)

    def _one(self, payload):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(URL, data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        last = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data
            except urllib.error.HTTPError as e:
                code = e.code
                last = "HTTP %s: %s" % (code, e.read().decode("utf-8", "replace")[:200])
                if code not in (429, 500, 502, 503, 504):
                    break
            except Exception as e:
                last = "%s: %s" % (type(e).__name__, str(e)[:200])
            time.sleep(min(30, 1.5 ** attempt))
        raise RuntimeError(last or "request failed")

    def ask_many(self, prompts, max_tokens):
        """prompts: list of (tag, prompt); returns dict tag -> content."""
        tasks = []
        for tag, prompt in prompts:
            k = self._key(prompt, max_tokens)
            if k not in self.cache:
                tasks.append((tag, prompt, k))
        # dedupe identical prompts by cache key
        unique = {}
        for tag, prompt, k in tasks:
            unique.setdefault(k, (prompt, []))[1].append(tag)
        todo = [(k, p, tags) for k, (p, tags) in unique.items()]

        def work(item):
            k, prompt, tags = item
            data = self._one({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                              "temperature": 0, "max_tokens": max_tokens})
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return k, tags, content, data.get("model", ""), usage

        done = 0
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
                for k, tags, content, model, usage in ex.map(work, todo):
                    with self.lock:
                        self.cache[k] = {"content": content, "model": model}
                        self.model_returned = model or self.model_returned
                        self.usage["calls"] += 1
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            self.usage[key] += int(usage.get(key, 0))
                        done += 1
                        if done % 20 == 0:
                            self._save()
                            print("  API progress: %d / %d new calls, tokens=%d" %
                                  (done, len(todo), self.usage["total_tokens"]), flush=True)
            with self.lock:
                self._save()
        out = {}
        for tag, prompt in prompts:
            out[tag] = self.cache[self._key(prompt, max_tokens)]["content"]
        return out


def metrics(preds, gold, support, flags=None):
    preds = list(preds)
    correct = np.array([p == g for p, g in zip(preds, gold)])
    support = np.array(support, dtype=bool)
    out = dict(accuracy=float(correct.mean()), unsupported=float((~support).mean()))
    if flags is not None:
        flag = np.array(flags, dtype=bool)
        ans = ~flag
        out.update(coverage=float(ans.mean()), flag_rate=float(flag.mean()),
                   answered_accuracy=float(correct[ans].mean()) if ans.any() else 0.0,
                   answered_unsupported=float((~support[ans]).mean()) if ans.any() else 1.0,
                   full_accuracy_with_abstain_wrong=float((correct & ans).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(EXP, "api_rerun_results.json"))
    args = ap.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and args.key_file:
        key = open(args.key_file, encoding="utf-8-sig").read().strip()
    if not key:
        raise SystemExit("No API key: set DEEPSEEK_API_KEY or pass --key-file")
    ds = Dataset()
    pipe = RAGPipeline()
    n = min(args.limit, len(ds.test))
    rows = ds.test[:n]
    gold = ["ABCD"[r["answer"]] for r in rows]
    # contexts
    old_ctx, new_ctx = [], []
    new_keys = []
    for i in range(n):
        rec = pipe.run_index(i, method="astar", budget=20, lam=0.3, n_seeds=3)
        new_keys.append([ev["key"] for ev in rec["evidence"]])
        new_ctx.append("\n\n".join(ev["passage"] for ev in rec["evidence"]))
        old_ctx.append("\n\n".join(ds.kb_en[ds.keys[j]] for j in ds.retrieval_e5_en[i, :3]))
    bm = BM25(ds.docs_bn())
    bm_idx = np.argsort(-bm.score([r["question"] for r in rows]), axis=1)[:, :3]
    b1_ctx = ["\n\n".join(ds.kb_bn[ds.keys[j]] for j in bm_idx[i]) for i in range(n)]

    client = Client(key, workers=args.workers)
    t0 = time.time()
    # generation
    tasks = []
    for i, r in enumerate(rows):
        tasks.append(("B0|%d" % i, question_block("", r)))
        tasks.append(("B1|%d" % i, question_block(b1_ctx[i], r)))
        tasks.append(("B2old|%d" % i, question_block(old_ctx[i], r)))
        tasks.append(("B2new|%d" % i, question_block(new_ctx[i], r)))
    print("generation tasks:", len(tasks), flush=True)
    gen = client.ask_many(tasks, 5)
    pred = {m: [letter(gen["%s|%d" % (m, i)]) for i in range(n)]
            for m in ("B0", "B1", "B2old", "B2new")}

    # consistency verification on old/new top3
    vtasks = []
    for i, r in enumerate(rows):
        vtasks.append(("Vold|%d" % i, verify_prompt(old_ctx[i], r, pred["B2old"][i])))
        vtasks.append(("Vnew|%d" % i, verify_prompt(new_ctx[i], r, pred["B2new"][i])))
    print("verify tasks:", len(vtasks), flush=True)
    ver = client.ask_many(vtasks, 3)
    flags = {m: [not ("YES" in ver["V%s|%d" % (m[2:], i)].upper()) for i in range(n)]
             for m in ("B2old", "B2new")}

    # repair flagged items using top-1 evidence
    rtasks = []
    for i, r in enumerate(rows):
        if flags["B2old"][i]:
            top1 = ds.kb_en[ds.keys[int(ds.retrieval_e5_en[i, 0])]]
            rtasks.append(("Rold|%d" % i, question_block(top1, r)))
        if flags["B2new"][i]:
            top1 = "\n\n".join(ev["passage"] for ev in pipe.run_index(i)["evidence"][:1])
            rtasks.append(("Rnew|%d" % i, question_block(top1, r)))
    print("repair tasks:", len(rtasks), flush=True)
    rep = client.ask_many(rtasks, 5)
    b3 = {}
    for m in ("old", "new"):
        full = []
        for i in range(n):
            raw = pred["B2%s" % m][i]
            if flags["B2%s" % m][i]:
                rr = letter(rep.get("R%s|%d" % (m, i), "?"))
                full.append(rr if rr in "ABCD" else raw)
            else:
                full.append(raw)
        b3[m] = full

    # gold-evidence support checks for each method's final prediction
    gtasks = []
    final_preds = dict(B0=pred["B0"], B1=pred["B1"], B2old=pred["B2old"],
                       B2new=pred["B2new"], B3old=b3["old"], B3new=b3["new"])
    for m, ps in final_preds.items():
        for i, r in enumerate(rows):
            if ps[i] in "ABCD":
                gtasks.append(("G|%s|%d" % (m, i), verify_prompt(r["passage_en"], r, ps[i])))
            else:
                gtasks.append(("G|%s|%d" % (m, i), None))
    real_tasks = [(t, p) for t, p in gtasks if p is not None]
    print("gold-support tasks:", len(real_tasks), flush=True)
    gov = client.ask_many(real_tasks, 3)
    support = {}
    for m, ps in final_preds.items():
        arr = []
        for i in range(n):
            p = ps[i]
            arr.append(False if p not in "ABCD" else ("YES" in gov["G|%s|%d" % (m, i)].upper()))
        support[m] = arr

    out = dict(meta=dict(model_requested=MODEL, model_returned=client.model_returned,
                         n=n, workers=args.workers, elapsed=round(time.time() - t0, 1),
                         usage=client.usage, prompt_note="Bengali question/options; DeepSeek-compatible API; temperature=0"),
               methods={}, new_evidence_keys=new_keys)
    for m in ("B0", "B1", "B2old", "B2new"):
        out["methods"][m] = dict(metrics(final_preds[m], gold, support[m]),
                                 items=[dict(id=rows[i]["id"], pred=final_preds[m][i],
                                             correct=final_preds[m][i] == gold[i],
                                             gold_support=support[m][i]) for i in range(n)])
    out["methods"]["B3old_Full"] = dict(metrics(final_preds["B3old"], gold, support["B3old"], flags["B2old"]),
                                      flag_rate=float(np.mean(flags["B2old"])),
                                      items=[dict(id=rows[i]["id"], pred=b3["old"][i],
                                                  correct=b3["old"][i] == gold[i],
                                                  gold_support=support["B3old"][i],
                                                  flag=flags["B2old"][i]) for i in range(n)])
    out["methods"]["B3new_Full"] = dict(metrics(final_preds["B3new"], gold, support["B3new"], flags["B2new"]),
                                      flag_rate=float(np.mean(flags["B2new"])),
                                      items=[dict(id=rows[i]["id"], pred=b3["new"][i],
                                                  correct=b3["new"][i] == gold[i],
                                                  gold_support=support["B3new"][i],
                                                  flag=flags["B2new"][i]) for i in range(n)])
    # B3-S selective metrics use raw B2 predictions for unflagged items, abstain on flagged
    for m in ("old", "new"):
        ans = [i for i in range(n) if not flags["B2%s" % m][i]]
        raw = pred["B2%s" % m]
        supp = support["B2%s" % m]
        out["methods"]["B3%s_S" % m] = dict(
            coverage=len(ans) / n, flag_rate=float(np.mean(flags["B2%s" % m])),
            answered_accuracy=float(np.mean([raw[i] == gold[i] for i in ans])) if ans else 0.0,
            answered_unsupported=float(np.mean([not supp[i] for i in ans])) if ans else 1.0,
            full_accuracy_with_abstain_wrong=float(np.mean([(raw[i] == gold[i]) and (i in ans) for i in range(n)])))
    out["previous_cached"] = {
        "B0_LLM_only": {"accuracy": 0.55, "unsupported": 0.45},
        "B1_Mono_RAG_BM25": {"accuracy": 0.76, "unsupported": 0.28},
        "B2_Bilingual_RAG_E5": {"accuracy": 0.82, "unsupported": 0.21},
        "B3_Full_Consistency": {"accuracy": 0.85, "unsupported": 0.22, "flag_rate": 0.36},
        "B3_S_Selective": {"coverage": 0.64, "answered_accuracy": 0.953125,
                            "answered_unsupported": 0.015625, "full_accuracy_with_abstain_wrong": 0.61}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("model_returned:", client.model_returned, "calls:", client.usage["calls"],
          "tokens:", client.usage["total_tokens"], "elapsed:", round(time.time() - t0, 1))
    for k, v in out["methods"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                  for kk, vv in v.items() if kk != "items"})
    print("saved", args.out)


if __name__ == "__main__":
    main()
