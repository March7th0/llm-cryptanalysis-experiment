# llm-cryptanalysis-experiment · 用 LLM 挑选差分分析输入差分的对照实验

在一个 16 位 SPN 玩具密码上，让大模型只凭规格推理提出「高差分概率的输入差分」，再与**完整穷举 65535 个非零输入差分的精确结果**对照，量化 LLM 在密码分析参数选择上的实际水平。

> 结论（两个模型臂、共 10 个样本）：
>
> - **MiniMax-M3.1-Flash**：5 个样本、去重后 29 个提议，命中穷举前 10 中的 9 个，最佳值排第 2（占全局最优 86.8%）；34% 的提议是双 nibble。
> - **deepseek-flash**：5 个样本、去重后只有 14 个提议（其中 1 个样本与另一个完全相同），命中前 10 中的 4 个，最佳值排第 3（86.1%）；**100% 的提议是单 nibble**，因此被单 nibble 启发式的天花板封顶。
> - 两个模型都**没有提出全局最优 `0xF00F`**（它是双 nibble）。
> - 随机基线最佳值仅排第 377；单 nibble 启发式（60 个候选）最佳值排第 3。
> - deepseek-flash 的 5 个样本几乎不变化（方差接近 0），因此**无法做显著性检验**，只能做描述性比较。

## 1. 实验对象

| 项 | 内容 |
| --- | --- |
| 密码 | 16 位 SPN：PRESENT 的 4-bit S-box + PRESENT 风格 pLayer（`P(i) = 4i mod 15`，`i = 15` 固定），分组由 64 位缩为 16 位 |
| 轮数 | 4 轮，每轮 = S-box 层 → 轮密钥 XOR → pLayer |
| 轮密钥 | 独立均匀随机，因此差分概率与密钥无关（引擎给出对密钥取平均的精确概率） |
| 度量 | 对每个非零输入差分，取「4 轮后所有非零输出差分的精确差分概率的最大值」 |
| 参考分布 | 完整穷举 65535 个非零输入差分，单核 316.6 s |
| LLM 臂 A | 5 个独立样本 × 10 个提议，去重后 29 个（MiniMax-M3.1-Flash） |
| LLM 臂 B | 5 个独立样本 × 10 个提议，去重后 14 个（deepseek-flash） |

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
`results/llm_proposals.json` 已随仓库提交，`analyze.py` 直接读取，不需要重新采样。

## 4. 结果

完整输出见 `results/summary.md` 与 `results/summary.json`。

### 4.1 各臂汇总（去重后）

| 臂 | n | 均值 | 中位数 | 最大值 | 占全局最优 | >=p99 | >=p99.9 | 最佳值名次 | 提议中位名次 | 单 nibble 占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm_m31 | 29 | 3.797e-4 | 4.063e-4 | 5.341e-4 | 86.8% | 29 | 20 | #2 | 18 | 66% |
| llm_ds | 14 | 4.397e-4 | 4.171e-4 | 5.300e-4 | 86.1% | 14 | 14 | #3 | 14 | 100% |
| llm_all | 30 | 3.807e-4 | 4.089e-4 | 5.341e-4 | 86.8% | 30 | 21 | #2 | 18 | 67% |
| random | 300 | 2.644e-5 | 2.132e-5 | 1.124e-4 | 18.3% | 2 | 0 | #377 | 32350 | 0% |
| nibble | 60 | 2.686e-4 | 2.384e-4 | 5.300e-4 | 86.1% | 59 | 29 | #3 | 67 | 100% |
| hill | 30 | 1.412e-4 | 9.517e-5 | 4.640e-4 | 75.4% | 15 | 4 | #11 | 569 | 10% |

- 穷举前 10 命中数：llm_m31 9/10，llm_ds 4/10，llm_all 9/10，random 0/10，nibble 5/10，hill 0/10
- 全局最优 `0xF00F`（m4 = 6.1548e-4）未被任何一臂提出
- 参考分布（65535 个非零输入差分）：median 2.123e-5，p95 4.894e-5，p99 8.586e-5，p99.9 2.388e-4，max 6.155e-4，max/median = 29.0

各臂定义：

- **llm_m31**：`results/llm_proposals.json` 中 model 为 MiniMax-M3.1-Flash 的 5 个样本，去重后 29 个
- **llm_ds**：同文件中 model 为 deepseek-flash 的 5 个样本，去重后 14 个
- **llm_all**：两个模型臂的并集，去重后 30 个
- **random**：300 个均匀随机非零差分（固定种子 20260409）
- **nibble**：恰好一个非零 nibble 的全部 60 个差分
- **hill**：爬山基线，30 个随机起点，每步尝试 16 个单比特翻转，最多 3 步

### 4.2 单样本口径

每个样本单独看，避免「并集掩盖单个样本质量」。

| 样本 | 模型 | 去重后 n | 最佳值 | 最佳值名次 | 命中前 10 | >=p99.9 | 单 nibble 占比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | MiniMax-M3.1-Flash | 10 | 5.300e-4 | #3 | 6 | 10 | 90% |
| #2 | MiniMax-M3.1-Flash | 10 | 5.300e-4 | #3 | 4 | 6 | 100% |
| #3 | MiniMax-M3.1-Flash | 10 | 5.300e-4 | #3 | 3 | 5 | 60% |
| #4 | MiniMax-M3.1-Flash | 10 | 5.341e-4 | #2 | 6 | 10 | 50% |
| #5 | MiniMax-M3.1-Flash | 10 | 5.300e-4 | #3 | 3 | 10 | 100% |
| #6 | deepseek-flash | 10 | 5.300e-4 | #3 | 3 | 10 | 100% |
| #7 | deepseek-flash | 10 | 5.300e-4 | #3 | 3 | 10 | 100% |
| #8 | deepseek-flash | 10 | 5.300e-4 | #3 | 3 | 10 | 100% |
| #9 | deepseek-flash | 10 | 5.300e-4 | #3 | 2 | 10 | 100% |
| #10 | deepseek-flash | 10 | 5.300e-4 | #3 | 3 | 10 | 100% |

单样本命中穷举前 10 的个数：M3.1 为 6/4/3/6/3（均值 4.40），deepseek-flash 为 3/3/3/2/3（均值 2.80）。

### 4.3 二元可判定口径

每个样本给出「是 / 否」结论，便于自动判定与复核。

| 模型臂 | 样本数 | 命中前 10 的样本 | 全部提议 >=p99 的样本 | 提出全局最优的样本 | 平均命中前 10 个数 |
| --- | --- | --- | --- | --- | --- |
| llm_m31 | 5 | 5 | 5 | 0 | 4.40 |
| llm_ds | 5 | 5 | 5 | 0 | 2.80 |

### 4.4 模型间比较

- 单样本最佳值均值：5.308e-4（M3.1）vs 5.300e-4（deepseek-flash）
- 单样本命中前 10 个数均值：4.40 vs 2.80
- 去重后的提议集合数：5 / 5 vs 4 / 5
- **精确置换检验不适用**：deepseek-flash 臂存在完全相同的重复样本（#8 与 #7 的 10 个提议逐个相同），样本不独立，p 值无意义。`analyze.py` 会自动检测这种重复并跳过检验。

### 4.5 结构解剖：活跃 nibble 个数

| 臂 | 1 个 | 2 个 | 3 个 | 4 个 |
| --- | --- | --- | --- | --- |
| llm_m31 | 19 | 10 | 0 | 0 |
| llm_ds | 14 | 0 | 0 | 0 |
| llm_all | 20 | 10 | 0 | 0 |
| random | 0 | 4 | 73 | 223 |
| nibble | 60 | 0 | 0 | 0 |
| hill | 3 | 8 | 11 | 8 |

穷举前 10 的活跃 nibble 个数：`0xF00F`=2、`0x9009`=2、`0x000D`=1、`0xD00D`=2、`0x0D00`=1、`0x0009`=1、`0x1001`=2、`0x0001`=1、`0x0900`=1、`0x7007`=2。

**这是本实验最有信息量的一条**：deepseek-flash 的 14 个提议全部落在单 nibble 空间内，而单 nibble 空间的最好结果就是 `0x000D`（第 3 名，86.1%）。它等于把「nibble 启发式」又走了一遍，只是把候选缩到 4 个 nibble 值（1/7/9/D/F）× 4 个位置。M3.1 有 10 个双 nibble 提议，因此触到了 `0x9009`（第 2 名，86.8%）。全局最优 `0xF00F` 需要两个 nibble 同时取 `0xF`，两个模型都没有提出。

## 5. 引擎与数据核验

- 精确差分引擎（`src/exact_dp.py`）用 4 次张量收缩实现按 nibble 的 S-box 差分转移，每轮约 4e6 次乘加，4 轮单次约 4.4 ms
- 自检：1/2/3/4 轮分布均归一（和为 1）；1 轮精确分布与 20 万对经验枚举的最大绝对误差 0.00133
- 表格一致性：随机抽 500 个非零输入差分重算，与 `results/dp_table.npz` 逐项完全一致（最大差 0）
- 为什么不用采样法：标定（`src/calibrate.py`，可重跑）显示 4 轮、4096 对时经验估计的 median 为 9.77e-4，约为精确中位数 2.12e-5 的 46 倍，max/median 仅 1.2；2048 对时 max/median 为 1.7。采样噪声底（约 1/n_pairs）远高于真实信号，因此评测改用无噪声的精确引擎

## 6. LLM 臂的采样方式与核验

- 采样方式：MiniMax Code 的子代理，**全新上下文**，提示词见 `prompts/subagent_prompt.txt`（样本编号处为 `#N`）
- 提示词明确要求不运行任何代码、工具、脚本、搜索或文件操作，只凭规格推理
- 两个臂用**逐字相同的提示词**，只有样本编号不同（#1–#5 给 M3.1 臂，#6–#10 给 deepseek 臂）
- 核验：10 个子会话的 `messages.jsonl` 中 `tool_use` 块数均为 0，每个会话恰好 1 条 user + 1 条 assistant 消息
- 模型以子会话日志为准，不以口头描述为准：
  - M3.1 臂：日志中 `model=MiniMax-M3.1-Flash`、`provider=minimax`
  - deepseek 臂：日志中 `model=deepseek-flash`、`provider=custom_provider:deepseek`（日志里没有版本号，因此本仓库只写 `deepseek-flash`）
- 每个样本的会话 id 记录在 `results/llm_proposals.json`；`analyze.py` 会自动剔除任何标记为 `used_tools: true` 的样本（本次剔除 0 个）
- deepseek 臂的日志只记录 `totalTokens`，没有 `output_tokens`，因此这 5 个样本不填 `output_tokens`
- 直连模型 API 的路径（`src/llm_arm.py`、`src/probe_llm.py`、`prompts/attack_param_prompt.txt`）因本机没有可用 API token 返回 401，**未产生任何数据**

## 7. 方法论（Human-in-the-loop）

本实验由人类研究者编排、AI 编程代理实现，分四段：

1. **需求拆解**：人类研究者阅读公开规格，确定实验对象（16 位 SPN、4 轮）、度量（4 轮后所有非零输出差分的精确差分概率的最大值）与对照口径（完整穷举 65535 个非零输入差分作为真值）。
2. **生成**：AI 编程代理（MiniMax Code）实现精确差分引擎、穷举表与两臂采样流程；提示词与采样核验见 §6。
3. **交叉验证**：引擎自检（1/2/3/4 轮分布归一、1 轮与 20 万对经验枚举对照）、随机 500 个差分重算与 `results/dp_table.npz` 逐项一致、10 个子会话 `tool_use` 块数均为 0（见 §5、§6）。
4. **判定**：人类研究者按口径判定是否验收，并决定发布。

模型以子会话日志为准：M3.1 臂 `model=MiniMax-M3.1-Flash`、deepseek 臂 `model=deepseek-flash`（日志无版本号）。已观测到的失败模式（deepseek 臂 100% 单 nibble、被单 nibble 启发式天花板封顶；两臂均未提出全局最优 `0xF00F`；deepseek 臂方差接近 0、无法做显著性检验）见 §4.5 与「局限与说明」，均为实测数据。

## 8. 局限与说明

- 玩具密码：16 位分组、4 轮，结论不能外推到真实密码
- LLM 臂样本量小：每臂 5 个样本
- deepseek-flash 臂方差接近 0（5 个样本只有 4 套不同提议），因此**只能做描述性比较，不能做显著性检验**
- 两个臂的最佳值差距很小（#2 vs #3，86.8% vs 86.1%）：在这个规模上，掌握 S-box 的 DDT 结构比长链推理更关键
- 全局最优 `0xF00F` 未被任何一臂提出
- 「命中前 10」这类口径依赖完整穷举表，因此只在这种玩具规模上可判定
- 本仓库代码由 AI 辅助生成（MiniMax Code）

## 9. 目录

```
src/spn.py                        16 位 SPN 的 S-box 层 / pLayer / 加密（自检与标定用）
src/exact_dp.py                   精确差分概率引擎（张量收缩）
src/selftest_engine.py            引擎自检
src/calibrate.py                  采样法信号强度标定
src/build_table.py                穷举 65535 个非零输入差分 -> results/dp_table.npz
src/analyze.py                    各臂汇总 + 单样本口径 + 二元判定 + 重复样本检测 -> results/summary.json / summary.md
src/llm_arm.py                    直连模型 API 的 LLM 臂（未产生数据）
src/probe_llm.py                  直连链路探针（未产生数据）
prompts/subagent_prompt.txt       实际发给子代理的提示词
prompts/attack_param_prompt.txt   直连 API 路径的提示词（未产生数据）
results/llm_proposals.json        10 个样本的原始提议与来源
results/dp_table.npz              65535 个非零输入差分的 3 / 4 轮最大精确差分概率
results/top200_m4.csv             穷举前 200 名
results/summary.json / summary.md 各臂汇总
```

## 10. 许可

MIT，见 `LICENSE`。
