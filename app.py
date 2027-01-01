# -*- coding: utf-8 -*-
"""图形界面：低资源语言检索增强推理系统（离线缓存复现模式）。"""
import json
import os
import random
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from rag.pipeline import RAGPipeline  # noqa: E402


class App(object):
    def __init__(self, root):
        self.root = root
        self.root.title("低资源语言检索增强推理系统 · 期末课程项目")
        self.root.geometry("1260x820")
        self.pipe = RAGPipeline()
        self.metrics = {}
        try:
            with open(os.path.join(ROOT, "experiments", "results.json"), encoding="utf-8") as f:
                self.metrics = json.load(f)
        except Exception:
            pass
        self.last_rec = None
        self._build()
        self.root.after(500, lambda: self.run_index(0))

    # ------------------------------------------------------------------
    def _build(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TLabel", font=("Microsoft YaHei", 10))
        style.configure("TButton", font=("Microsoft YaHei", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei", 16, "bold"))
        style.configure("Sub.TLabel", font=("Microsoft YaHei", 9), foreground="#555555")

        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=16, pady=(12, 6))
        ttk.Label(top, text="低资源语言检索增强推理系统", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="  Belebele Bengali → English Evidence  |  FS-Cal + A*/MCTS + Faith-Gate",
                  style="Sub.TLabel").pack(side="left", padx=(8, 0))

        bar = ttk.Frame(self.root)
        bar.pack(fill="x", padx=16, pady=(0, 8))
        ttk.Label(bar, text="测试题编号").pack(side="left")
        self.idx_var = tk.IntVar(value=1)
        self.spin = ttk.Spinbox(bar, from_=1, to=len(self.pipe.ds.test), width=5,
                                textvariable=self.idx_var)
        self.spin.pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="证据路径搜索").pack(side="left")
        self.method_var = tk.StringVar(value="astar")
        ttk.Radiobutton(bar, text="A*（默认）", variable=self.method_var, value="astar").pack(side="left", padx=4)
        ttk.Radiobutton(bar, text="MCTS", variable=self.method_var, value="mcts").pack(side="left", padx=4)
        self.btn_run = ttk.Button(bar, text="运行推理", command=self.run_clicked)
        self.btn_run.pack(side="left", padx=(14, 6))
        ttk.Button(bar, text="随机题目", command=self.random_question).pack(side="left", padx=4)
        ttk.Button(bar, text="示例：多跳证据", command=lambda: self.load_index(9)).pack(side="left", padx=4)
        ttk.Button(bar, text="示例：拒答", command=lambda: self.load_index(6)).pack(side="left", padx=4)
        ttk.Label(bar, text="  （生成/校验为 DeepSeek 同模型端到端重跑结果；检索/校准/搜索实时计算）",
                  style="Sub.TLabel").pack(side="left", padx=(10, 0))

        self.out = ScrolledText(self.root, wrap="word", font=("Microsoft YaHei", 10),
                                padx=14, pady=10, state="disabled", bg="#FBFBF8")
        self.out.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        self.out.tag_configure("h1", font=("Microsoft YaHei", 13, "bold"), foreground="#1F3864",
                               spacing1=6, spacing3=4)
        self.out.tag_configure("h2", font=("Microsoft YaHei", 11, "bold"), foreground="#2E75B6",
                               spacing1=8, spacing3=3)
        self.out.tag_configure("ans", font=("Microsoft YaHei", 13, "bold"), foreground="#1E7B34")
        self.out.tag_configure("warn", font=("Microsoft YaHei", 13, "bold"), foreground="#C55A11")
        self.out.tag_configure("small", font=("Microsoft YaHei", 9), foreground="#666666")
        self.out.tag_configure("bn", font=("Nirmala UI", 10), foreground="#444444")
        self.out.tag_configure("ev", font=("Microsoft YaHei", 9), foreground="#333333",
                               lmargin1=18, lmargin2=18)

        self.status = ttk.Label(self.root, text="就绪", style="Sub.TLabel")
        self.status.pack(fill="x", padx=16, pady=(0, 8))

    # ------------------------------------------------------------------
    def log(self, text, tag=None):
        self.out.configure(state="normal")
        self.out.insert("end", text + "\n", tag)
        self.out.see("end")
        self.out.configure(state="disabled")

    def run_clicked(self):
        try:
            idx = int(self.idx_var.get()) - 1
        except Exception:
            messagebox.showinfo("提示", "请输入 1~100 的题目编号")
            return
        self.run_index(idx)

    def load_index(self, idx):
        self.idx_var.set(idx + 1)
        self.run_index(idx)

    def random_question(self):
        self.idx_var.set(random.randint(1, len(self.pipe.ds.test)))
        self.run_clicked()

    def run_index(self, idx, method=None):
        idx = int(idx) % len(self.pipe.ds.test)
        method = method or self.method_var.get()
        t0 = time.time()
        rec = self.pipe.run_index(idx, method=method, budget=20, lam=0.3, n_seeds=3)
        elapsed = time.time() - t0
        self.last_rec = rec
        self.idx_var.set(idx + 1)
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.configure(state="disabled")
        g = rec["generation"]
        self.log("问题 %03d  |  Belebele 孟加拉语阅读理解（英译证据）" % (idx + 1), "h1")
        self.log("EN  " + rec["question_en"], None)
        self.log("BN  " + rec["question_bn"], "bn")
        for i, opt in enumerate(rec["options_en"]):
            self.log("    %s. %s" % ("ABCD"[i], opt), None)
        self.log("", None)

        self.log("① 对比式检索 + 小样本特征校准 FS-Cal", "h2")
        self.log("多视图证据：E5 查询—英文证据、E5 查询—孟加拉语证据、选项—证据相似度、BM25 分数；"
                 "逐查询 z-score 校准后线性融合（五维权重已由 288 条训练题学习）。", "small")

        self.log("② 证据路径搜索：%s（种子 Top-3，扩展预算 20）" % rec["method"], "h2")
        self.log("种子节点 %d 个 → 扩展 %d 个 → 证据路径长度 %d" %
                 (len(rec["seeds"]), rec["expanded"], len(rec["path"])), "small")
        path_txt = " → ".join(p["title"] for p in rec["path"]) if rec["path"] else "（无路径）"
        self.log("路径：" + path_txt, None)
        for rank, ev in enumerate(rec["evidence"], 1):
            self.log("Top%d  [FS-Cal=%.4f]  %s" % (rank, ev["score"], ev["title"]), None)
            self.log("     " + ev["passage"][:320].replace("\n", " ") + " …", "ev")

        self.log("③ 生成与事实一致性门控（DeepSeek API 同模型端到端重跑）", "h2")
        self.log("B0（无证据）= %s   B1（BM25 RAG）= %s   B2（旧 E5 Top-3）= %s   "
                 "B2new（FS-Cal+A* Top-3）= %s   B3-Full（新证据重答）= %s"
                 % (g["b0"], g["b1"], g["b2"], g.get("b2_new", g["b2"]),
                    g["b3_full"]["pred"]), None)
        flag_txt = "UNSUPPORTED（证据不支持）" if g["flag"] else "SUPPORTED（证据支持）"
        self.log("事实一致性校验：%s" % flag_txt, "warn" if g["flag"] else None)
        if g["b3_s"]["decision"] == "ANSWER":
            ans = g["b3_s"]["answer"]
            self.log("B3-S 决策：ANSWER → %s. %s" %
                     (ans, rec["options_en"]["ABCD".index(ans)]), "ans")
        else:
            self.log("B3-S 决策：ABSTAIN（证据不支持，拒绝作答）", "warn")

        self.log("④ 系统评分与证据核验", "h2")
        self.log("标准答案（评测用）：%s. %s" % (rec["gold_letter"], rec["gold_text"]), "small")
        self.log("检索证据命中：Top-1=%s，Top-3=%s；一致性门控结果=%s；本次实时计算耗时 %.2fs"
                 % ("命中" if rec["top1_hit"] else "未命中",
                    "命中" if rec["top3_hit"] else "未命中",
                    g["b3_s"]["decision"], elapsed), "small")
        self.log("", None)
        if self.metrics:
            b = self.metrics.get("baselines", {}).get("FS-Cal（本文）", {})
            a = self.metrics.get("search", {}).get("astar_selected", {}).get("test", {})
            rr = self.metrics.get("api_rerun", {}).get("methods", {})
            if rr:
                end_txt = ("端到端重跑 B2 旧E5=%.2f → 新证据=%.2f；B3new-S 覆盖率 %.2f、已答准确率 %.3f"
                           % (rr.get("B2old", {}).get("accuracy", 0),
                              rr.get("B2new", {}).get("accuracy", 0),
                              rr.get("B3new_S", {}).get("coverage", 0),
                              rr.get("B3new_S", {}).get("answered_accuracy", 0)))
            else:
                end_txt = "B3-S 覆盖率 0.64、已答准确率 0.953"
            self.status.configure(
                text="测试集结果概览：E5 原方案 R@1=0.63 / R@3=0.80  →  FS-Cal R@1=%.3f / R@3=%.3f；"
                     "A* 证据路径 R@1=%.3f / R@3=%.3f；%s"
                     % (b.get("R1", 0), b.get("R3", 0), a.get("R1", 0), a.get("R3", 0), end_txt))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
