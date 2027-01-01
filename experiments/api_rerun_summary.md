# 同模型端到端 DeepSeek 重跑结果

- 模型请求 deepseek-chat，服务返回 deepseek-flash；n=100；调用 794 次；tokens=251520；耗时 81.1s

| 方法 | 准确率 | 证据不支持率 | 说明 |
|---|---:|---:|---|
| B0 | 0.590 | 0.410 |  |
| B1 | 0.780 | 0.260 |  |
| B2old | 0.800 | 0.200 |  |
| B2new | 0.900 | 0.150 |  |
| B3old_Full | 0.820 | 0.220 | flag率 0.38 |
| B3new_Full | 0.910 | 0.160 | flag率 0.27 |
| B3new_S | 0.973* | 0.027* | 覆盖率 0.730；拒答计错全量 0.710 |

## 校准门控（10 次重复 5 折交叉验证）

- all: coverage 0.892±0.024, answered_acc 0.923±0.005, unsupported 0.123±0.012, full_acc 0.822±0.021
- no_flag: coverage 0.873±0.024, answered_acc 0.909±0.004, unsupported 0.151±0.005, full_acc 0.793±0.022
- retrieval_only: coverage 0.853±0.023, answered_acc 0.935±0.009, unsupported 0.131±0.009, full_acc 0.796±0.020
- flag_agreement: coverage 0.778±0.034, answered_acc 0.944±0.013, unsupported 0.066±0.018, full_acc 0.732±0.024
- flag_only: coverage 0.584±0.115, answered_acc 0.777±0.152, unsupported 0.222±0.151, full_acc 0.567±0.113

## 规则

- B3new-Full（全答）: coverage 1.000, answered_acc 0.910, unsupported 0.160, full_acc 0.910
- B3new-S（严格拒答）: coverage 0.730, answered_acc 0.973, unsupported 0.027, full_acc 0.710
- 规则R1: 未标记 或 B3=B1=B2new: coverage 0.910, answered_acc 0.934, unsupported 0.132, full_acc 0.850
- 规则R2: 未标记 或 B3=B1: coverage 0.920, answered_acc 0.935, unsupported 0.130, full_acc 0.860
- 规则R3: 未标记 或 B3=B2new: coverage 0.970, answered_acc 0.918, unsupported 0.144, full_acc 0.890
- 规则R4: 未标记 或 B3=B1=B2new=B0: coverage 0.860, answered_acc 0.942, unsupported 0.116, full_acc 0.810
