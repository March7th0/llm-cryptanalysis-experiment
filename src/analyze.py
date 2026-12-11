"""
汇总评测：把各臂提议的输入差分与完整穷举表（65535 个非零差分）对照。

臂：
  llm      - results/llm_proposals.json 中记录的全部提议（去重）
  random   - 300 个均匀随机非零差分（固定种子）
  nibble   - 启发式：恰好一个非零 nibble 的全部 60 个差分
  hill     - 爬山基线：30 个随机起点，每步尝试 16 个单比特翻转，最多 3 步
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

tab = np.load(os.path.join(RES, "dp_table.npz"))
m4 = tab["m4"]
m3 = tab["m3"]
dist = m4[1:]

thr95 = float(np.percentile(dist, 95))
thr99 = float(np.percentile(dist, 99))
thr999 = float(np.percentile(dist, 99.9))
best = float(dist.max())


def summarize(values, name):
    v = np.asarray([m4[int(x)] for x in values], dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"arm": name, "n": 0}
    top = float(v.max())
    return {
        "arm": name,
        "n": n,
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "max": float(top),
        "max_ratio_to_global_best": float(top / best),
        "count_ge_p95": int((v >= thr95).sum()),
        "count_ge_p99": int((v >= thr99).sum()),
        "count_ge_p999": int((v >= thr999).sum()),
        "best_percentile": float((dist < top).mean() * 100.0),
        "best_rank": int((dist > top).sum()) + 1,
    }


arms = {}

# --- LLM 臂 ---
llm_path = os.path.join(RES, "llm_proposals.json")
llm_vals = []
llm_meta = []
if os.path.exists(llm_path):
    with open(llm_path, encoding="utf-8") as f:
        llm_meta = json.load(f)
    seen = set()
    excluded = []
    for entry in llm_meta:
        if entry.get("used_tools"):
            excluded.append(entry.get("sample_id"))
            continue
        for p in entry.get("proposals", []):
            s = str(p).strip()
            if s.lower().startswith("0x"):
                s = s[2:]
            try:
                x = int(s, 16)
            except ValueError:
                continue
            if 0 < x < 65536 and x not in seen:
                seen.add(x)
                llm_vals.append(x)
arms["llm"] = summarize(llm_vals, "llm")

# --- 随机基线 ---
rng = np.random.default_rng(20260409)
rand_vals = rng.integers(1, 65536, size=300)
arms["random"] = summarize(rand_vals, "random")

# --- 单 nibble 启发式 ---
nib = []
for pos in range(4):
    for val in range(1, 16):
        nib.append(val << (4 * pos))
arms["nibble"] = summarize(nib, "nibble")

# --- 爬山基线 ---
hill_final = []
for _ in range(30):
    cur = int(rng.integers(1, 65536))
    cur_v = float(m4[cur])
    for _step in range(3):
        improved = False
        for bit in range(16):
            cand = cur ^ (1 << bit)
            if cand == 0:
                continue
            v = float(m4[cand])
            if v > cur_v:
                cur, cur_v = cand, v
                improved = True
        if not improved:
            break
    hill_final.append(cur)
arms["hill"] = summarize(hill_final, "hill")

# --- 穷举最优 ---
order = np.argsort(-m4)
top10 = [
    {"rank": i + 1, "delta_in": "0x%04X" % int(idx), "m4": float(m4[idx]), "m3": float(m3[idx])}
    for i, idx in enumerate(order[:10])
]

top10_set = set(int(i) for i in order[:10])
arm_vals = {
    "llm": llm_vals,
    "random": [int(x) for x in rand_vals],
    "nibble": nib,
    "hill": hill_final,
}
coverage = {k: sum(1 for x in v if int(x) in top10_set) for k, v in arm_vals.items()}
best_idx = int(order[0])
best_proposed = any(int(x) == best_idx for v in arm_vals.values() for x in v)

summary = {
    "cipher": "16-bit SPN, PRESENT S-box + PRESENT-style pLayer, 4 rounds, independent XOR round keys",
    "metric": "max over nonzero output differences of the exact 4-round differential probability",
    "distribution": {
        "n": int(dist.size),
        "min": float(dist.min()),
        "median": float(np.median(dist)),
        "p95": thr95,
        "p99": thr99,
        "p999": thr999,
        "max": best,
        "max_over_median": float(best / np.median(dist)),
    },
    "arms": arms,
    "llm_excluded_samples": excluded,
    "top10_coverage": coverage,
    "global_best_proposed_by_any_arm": best_proposed,
    "top10": top10,
    "llm_samples": [{
        "sample_id": e.get("sample_id"),
        "source": e.get("source"),
        "model": e.get("model"),
        "used_tools": bool(e.get("used_tools", False)),
        "n": len(e.get("proposals", [])),
    } for e in llm_meta],
}

with open(os.path.join(RES, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

lines = []
lines.append("| 臂 | n | 均值 | 中位数 | 最大值 | 占全局最优 | >=p95 | >=p99 | >=p99.9 | 最佳值名次 |")
lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for key in ("llm", "random", "nibble", "hill"):
    a = arms[key]
    if a.get("n", 0) == 0:
        lines.append("| %s | 0 | - | - | - | - | - | - | - | - |" % key)
        continue
    lines.append("| %s | %d | %.4g | %.4g | %.4g | %.1f%% | %d | %d | %d | #%d |" % (
        key, a["n"], a["mean"], a["median"], a["max"],
        a["max_ratio_to_global_best"] * 100.0, a["count_ge_p95"], a["count_ge_p99"],
        a["count_ge_p999"], a["best_rank"]))
lines.append("")
lines.append("穷举前 10 命中数：" + "，".join("%s %d/10" % (k, coverage[k]) for k in ("llm", "random", "nibble", "hill")))
if not best_proposed:
    lines.append("全局最优 %s（m4=%.6g）未被任何一臂提出。" % (top10[0]["delta_in"], top10[0]["m4"]))
lines.append("")
lines.append("穷举最优 10 个输入差分：")
for t in top10:
    lines.append("- %s  m4=%.6g  m3=%.6g" % (t["delta_in"], t["m4"], t["m3"]))

with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("")
print("分布: n=%d median=%.4g p95=%.4g p99=%.4g max=%.4g (max/median=%.1f)" % (
    dist.size, np.median(dist), thr95, thr99, best, best / np.median(dist)))
