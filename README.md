# 面向低资源语言的检索增强推理：小样本特征校准与证据路径搜索

《人工智能》期末课程论文项目。以 **Belebele 孟加拉语阅读理解**为对象，构建“对比式检索—小样本特征校准（FS-Cal）—证据路径搜索（A*/MCTS）—事实一致性门控（B3-S）”四层推理系统。配套期末论文、图形界面、1 分钟 DEMO 视频与可复现实验脚本。

项目仓库：https://github.com/LLLyuo/lowres-rag-final

## 快速开始

```powershell
# 1) 复现全部实验（约 40 秒，仅需 numpy + matplotlib）
python experiments/run_experiments.py

# 2) 启动图形界面（需要 tkinter 与 Pillow）
python app.py

# 3) 命令行演示
python demo.py --demo
python demo.py --index 10 --method mcts
```

Windows 下可直接双击 `run_gui.bat` / `run_demo.bat`。系统展示同模型 DeepSeek 端到端重跑结果（响应缓存于 `experiments/api_rerun_cache.json`）；检索相似度、特征校准、A*/MCTS 路径搜索在运行时实时计算，无需网络或 API 密钥。

## 目录结构

```
final_lowres_rag/
├── data/processed/          缓存数据：Belebele 288/100/100 划分、488 篇英/孟证据、
│                            E5 向量、DeepSeek B0/B1/B2/B3 真实调用输出
├── rag/
│   ├── data.py              数据集与缓存加载
│   ├── features.py          BM25 + 五维多视图证据特征 + 逐查询 z-score
│   ├── calibration.py       FS-Cal：列表级逻辑回归排序器与检索指标
│   ├── search.py            证据图、种子、A*、MCTS
│   ├── verification.py      B3-S 指标、校准门控、5 折交叉验证
│   └── pipeline.py          端到端编排（检索→校准→路径搜索→API重跑结果/门控）
├── experiments/
│   ├── run_experiments.py   一键复现全部表格与插图
│   ├── results.json         全部指标（检索/消融/学习曲线/搜索/门控）
│   ├── run_api_rerun.py     同模型 DeepSeek 端到端重跑（B0/B1/旧E5/新证据/B3）
│   ├── analyze_api_rerun.py 新结果门控分析与插图
│   ├── api_rerun_results.json / api_rerun_cache.json  端到端结果与原始响应缓存
│   ├── summary.md           结果摘要
│   ├── fs_cal.json          FS-Cal 权重
│   └── figures/             论文插图
├── scripts/                 原始数据准备、E5 编码、DeepSeek API 调用与一致性校验脚本
├── recording/               1 分钟 DEMO 视频、标题卡与录制/编码脚本
├── app.py / demo.py         图形界面 / 命令行演示
├── run_gui.bat / run_demo.bat
└── requirements.txt
```

## 核心结果

| 项目 | 结果 |
|---|---|
| 原 E5 英文证据检索 | R@1 0.630 / R@3 0.800 / MRR 0.719 |
| **FS-Cal（本文）** | **R@1 0.900 / R@3 0.940 / MRR 0.927** |
| 仅 20 条训练支撑样本 | R@1 0.874 / R@3 0.946 |
| A* 证据路径（20 扩展） | R@1 0.900 / R@3 0.940 / MRR 0.927 |
| MCTS 证据路径（50 模拟） | R@1 0.900 / R@3 0.940 / MRR 0.927，扩展 37.4 |
| 原 E5 Top-3 漏检 20 题 | A* 新路径恢复 16 题（80%） |
| DeepSeek 同模型端到端重跑（100 题） | B0 59.0% → B1 78.0% → B2旧E5 80.0% → **B2new FS-Cal+A* 90.0%** |
| 新证据 B3-Full / B3-S | B3-Full 准确率 91.0%、不支持率 16.0%；B3-S 覆盖率 73.0%，已答准确率 97.3%，已答不支持率 2.7%，拒答计错全量 71.0% |

说明：本文使用 DeepSeek API 对 100 题重新调用（请求 `deepseek-chat`，服务返回 `deepseek-flash`；794 次有效调用、251,520 tokens；温度 0）。同模型对照下，新证据把 B2 准确率由 80.0% 提高到 90.0%；B3new-S 覆盖率由 62.0% 提高到 73.0%、拒答计错全量准确率由 59.0% 提高到 71.0%。前期第 5 次报告的缓存结果（B2 82.0%）也保留在数据中作为参照。

## 复现原始真实调用（可选）

`scripts/` 保留前期原始协议；端到端重跑使用 `experiments/run_api_rerun.py`：

```powershell
# 下载 Belebele 并解压到 data/belebele/Belebele/
python scripts/prepare_data.py
# 将 multilingual-e5-small 放到 models/multilingual-e5-small/，安装 torch/transformers 后
python scripts/embed_e5.py
$env:DEEPSEEK_API_KEY = "sk-..."
python experiments/run_api_rerun.py --limit 100
python experiments/analyze_api_rerun.py
python scripts/run_api_experiment.py
python scripts/verify_final.py
python scripts/selective_metrics.py
```

代码与数据均不包含 API 密钥。E5 模型权重（约 470 MB）未随仓库提交，请从 HuggingFace `intfloat/multilingual-e5-small` 下载。

## 交付材料

- 论文：`202522110316_罗杨_面向低资源语言的检索增强推理.docx` / `.pdf`
- 演示视频：`recording/低资源RAG推理系统_1分钟DEMO.mp4`（57.2 秒，窗口级真实运行录屏）
- 系统实现：`app.py`（图形界面）与 `rag/`（后台管线）
- 实验结果：`experiments/results.json`、`experiments/api_rerun_results.json`、`experiments/api_rerun_gate.json`、`experiments/summary.md`、`experiments/figures/`
- GitHub 链接：请在创建远程仓库后填入论文封面“Github网址”一栏与附录。

## 学术诚信备注

- Belebele 检索、FS-Cal、A*/MCTS、门控交叉验证均为本文新实现并真实运行，数字来自 `results.json`。
- DeepSeek 端到端重跑为本文真实 API 调用：794 次有效调用、251,520 tokens；所有响应缓存于 `api_rerun_cache.json`，不包含 API 密钥。
- 未开展独立多人人工评估；论文将其列为不足。`experiments/human_eval_sheet.csv` 已完成最终系统 20 题小规模人工复核（AI 辅助预填 + 作者逐题确认，复核人罗杨，日期 2027-01-01）：10 道已答题中 9 道证据支持且正确、1 道（#81）错误；10 道拒答题中 6 道拒答合理、4 道属误拒（#10、#34、#83、#91）。该复核为单标注者、非双盲，不等同于多人独立评估。
- 界面中英文题面/选项采用 Belebele 官方英文对照 `data/processed/test_en_official.json`，与孟加拉语原题逐题对应；系统实际输入仍为孟加拉语。
