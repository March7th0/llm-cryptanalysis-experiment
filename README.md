# llm-cryptanalysis-experiment · 用 LLM 挑选差分分析输入差分的对照实验

在一个 16 位 SPN 玩具密码上，让大模型只凭规格推理提出「高差分概率的输入差分」，再与**完整穷举 65535 个非零输入差分的精确结果**对照，量化 LLM 在密码分析参数选择上的实际水平。

> 结论：LLM 臂（5 个独立样本、去重后 29 个提议）命中穷举前 10 中的 9 个，最佳值排第 2（占全局最优 86.8%），但**没有提出全局最优 `0xF00F`**；单 nibble 启发式几乎同样强（最佳值排第 3），随机基线最佳值仅排第 377。

## 1. 实验对象

| 项 | 内容 |
| --- | --- |
| 密码 | 16 位 SPN：PRESENT 的 4-bit S-box + PRESENT 风格 pLayer（`P(i) = 4i mod 15`，`i = 15` 固定），分组由 64 位缩为 16 位 |
| 轮数 | 4 轮，每轮 = S-box 层 → 轮密钥 XOR → pLayer |
| 轮密钥 | 独立均匀随机，因此差分概率与密钥无关（引擎给出对密钥取平均的精确概率） |
| 度量 | 对每个非零输入差分，取「4 轮后所有非零输出差分的精确差分概率的最大值」 |
| 参考分布 | 完整穷举 65535 个非零输入差分，单核 316.6 s |
| LLM 臂 | 5 个独立样本 × 10 个提议，去重后 29 个 |
| 模型 | MiniMax-M3.1-Flash（子代理采样，提示词禁用工具，仅推理） |

## 2. 运行环境

| 项 | 值 |
| --- | --- |
| 平台 | Windows 11 x64 |
| Python | 3.13.5 |
| numpy | 2.4.2 |
| 依赖 | 仅 numpy，无其他运行时依赖 |

## 3. 复现方式

```powershell
python src/selftest_engine.py   # 引擎自检：1/2/3/4 轮分布归一 + 1 轮经验枚举对照
python src/build_table.py       # 重新穷举 65535 个非零输入差分（单核约 5 分钟）
python src/analyze.py           # 汇总各臂，写出 results/summary.json 与 summary.md
```

`results/dp_table.npz` 已随仓库提交，因此 `analyze.py` 不需要先跑 `build_table.py`。

## 4. 结果

完整输出见 `results/summary.md` 与 `results/summary.json`。

| 臂 | n | 均值 | 中位数 | 最大值 | 占全局最优 | >=p95 | >=p99 | >=p99.9 | 最佳值名次 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm | 29 | 3.797e-4 | 4.063e-4 | 5.341e-4 | 86.8% | 29 | 29 | 20 | #2 |
| random | 300 | 2.644e-5 | 2.132e-5 | 1.124e-4 | 18.3% | 21 | 2 | 0 | #377 |
| nibble | 60 | 2.686e-4 | 2.384e-4 | 5.300e-4 | 86.1% | 60 | 59 | 29 | #3 |
| hill | 30 | 1.412e-4 | 9.517e-5 | 4.640e-4 | 75.4% | 23 | 15 | 4 | #11 |

- 穷举前 10 命中数：llm 9/10，random 0/10，nibble 5/10，hill 0/10
- 全局最优 `0xF00F`（m4 = 6.1548e-4）未被任何一臂提出
- 参考分布（65535 个非零输入差分）：median 2.123e-5，p95 4.894e-5，p99 8.586e-5，p99.9 2.388e-4，max 6.155e-4，max/median = 29.0

各臂定义：

- **llm**：`results/llm_proposals.json` 中 5 个样本的全部提议，去重后 29 个
- **random**：300 个均匀随机非零差分（固定种子 20260409）
- **nibble**：恰好一个非零 nibble 的全部 60 个差分
- **hill**：爬山基线，30 个随机起点，每步尝试 16 个单比特翻转，最多 3 步

## 5. 引擎与数据核验

- 精确差分引擎（`src/exact_dp.py`）用 4 次张量收缩实现按 nibble 的 S-box 差分转移，每轮约 4e6 次乘加，4 轮单次约 4.4 ms
- 自检：1/2/3/4 轮分布均归一（和为 1）；1 轮精确分布与 20 万对经验枚举的最大绝对误差 0.00133
- 表格一致性：随机抽 500 个非零输入差分重算，与 `results/dp_table.npz` 逐项完全一致（最大差 0）
- 为什么不用采样法：标定（`src/calibrate.py`，可重跑）显示 4 轮、4096 对时经验估计的 median 为 9.77e-4，约为精确中位数 2.12e-5 的 46 倍，max/median 仅 1.2；2048 对时 max/median 为 1.7。采样噪声底（约 1/n_pairs）远高于真实信号，因此评测改用无噪声的精确引擎

## 6. LLM 臂的采样方式与核验

- 采样方式：MiniMax Code 的 `explore` 子代理，**全新上下文**，提示词见 `prompts/subagent_prompt.txt`（样本编号处为 `#N`）
- 提示词明确要求不运行任何代码、工具、脚本、搜索或文件操作，只凭规格推理
- 核验：5 个子会话的 `messages.jsonl` 中 `tool_use` 块数均为 0，只有 `text` / `thinking` 块；每个会话恰好 1 条 user + 1 条 assistant 消息
- 模型以会话日志为准：5 个样本均为 **MiniMax-M3.1-Flash**
- 每个样本的会话 id 与输出 token 数记录在 `results/llm_proposals.json`；`analyze.py` 会自动剔除任何标记为 `used_tools: true` 的样本（本次剔除 0 个）
- 直连模型 API 的路径（`src/llm_arm.py`、`src/probe_llm.py`、`prompts/attack_param_prompt.txt`）因本机没有可用 API token 返回 401，**未产生任何数据**

## 7. 局限与说明

- 玩具密码：16 位分组、4 轮，结论不能外推到真实密码
- LLM 臂样本量小：5 个样本、29 个去重提议
- LLM 臂与单 nibble 启发式差距很小（最佳值 #2 vs #3，86.8% vs 86.1%）：在这个规模上，掌握 S-box 的 DDT 结构比长链推理更关键
- 全局最优 `0xF00F` 未被任何一臂提出
- 本仓库代码由 AI 辅助生成（MiniMax Code）

## 8. 目录

```
src/spn.py                        16 位 SPN 的 S-box 层 / pLayer / 加密（自检与标定用）
src/exact_dp.py                   精确差分概率引擎（张量收缩）
src/selftest_engine.py            引擎自检
src/calibrate.py                  采样法信号强度标定
src/build_table.py                穷举 65535 个非零输入差分 -> results/dp_table.npz
src/analyze.py                    各臂汇总 -> results/summary.json / summary.md
src/llm_arm.py                    直连模型 API 的 LLM 臂（未产生数据）
src/probe_llm.py                  直连链路探针（未产生数据）
prompts/subagent_prompt.txt       实际发给子代理的提示词
prompts/attack_param_prompt.txt   直连 API 路径的提示词（未产生数据）
results/llm_proposals.json        5 个样本的原始提议与来源
results/dp_table.npz              65535 个非零输入差分的 3 / 4 轮最大精确差分概率
results/top200_m4.csv             穷举前 200 名
results/summary.json / summary.md 各臂汇总
```

## 9. 许可

MIT，见 `LICENSE`。
