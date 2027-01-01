# -*- coding: utf-8 -*-
"""命令行演示：在 Belebele 测试题上运行 FS-Cal + A*/MCTS 证据路径搜索 + 事实一致性门控。"""
import argparse
import io
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from rag.pipeline import RAGPipeline, demo_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0, help="1-based test question index (1..100)")
    ap.add_argument("--method", choices=["astar", "mcts"], default="astar")
    ap.add_argument("--demo", action="store_true", help="run 3 representative cases")
    args = ap.parse_args()
    pipe = RAGPipeline()
    if args.demo:
        cases = [(0, "astar"), (8, "astar"), (8, "mcts"), (6, "astar")]
    else:
        cases = [(max(0, args.index - 1), args.method)]
    lines = ["#" * 78,
             "# 低资源语言检索增强推理系统 · 命令行演示（离线缓存复现模式）",
             "# E5/DeepSeek 输出为真实调用缓存；检索、校准与路径搜索实时计算",
             "#" * 78]
    for idx, method in cases:
        rec = pipe.run_index(idx, method=method, budget=20, lam=0.3, n_seeds=3)
        lines.append(demo_text(rec))
    out = "\n".join(lines)
    print(out)
    log = os.path.join(ROOT, "experiments", "demo_output.txt")
    with open(log, "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print("\n写入:", log)


if __name__ == "__main__":
    main()
