"""
汇总评测：把各臂提议的输入差分与完整穷举表（65535 个非零差分）对照。

臂：
  llm_m31  - results/llm_proposals.json 中 MiniMax-M3.1-Flash 的全部提议（去重）
  llm_ds   - 同上，DeepSeek 系列模型的全部提议（去重）
  llm_all  - 两个模型臂的并集（去重）
  random   - 300 个均匀随机非零差分（固定种子）
  nibble   - 启发式：恰好一个非零 nibble 的全部 60 个差分
  hill     - 爬山基线：30 个随机起点，每步尝试 16 个单比特翻转，最多 3 步

额外输出：
  - 单样本口径：每个样本单独命中穷举前 10 的个数、最佳值名次
  - 二元可判定口径：样本是否命中前 10 / 提议是否全部 >= p99 / 是否提出全局最优
  - 结构解剖：活跃 nibble 个数分布、落入单 nibble 启发式空间的比例
  - 模型间精确置换检验（穷举全部 C(n+m, n) 种分组，不抽样）
"""
import itertools
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

tab = np.load(os.path.join(RES, "dp_table.npz"))
m4 = tab["m4"]
m3 = tab["m3"]
dist = m4[1:]  # 65535 个非零输入差分

thr95 = float(np.percentile(dist, 95))
thr99 = float(np.percentile(dist, 99))
thr999 = float(np.percentile(dist, 99.9))
best = float(dist.max())

sorted_desc = np.sort(dist)[::-1]


def rank_of(x):
    """竞争名次：严格大于 m4[x] 的非零差分个数 + 1"""
    v = float(m4[int(x)])
    return int(np.searchsorted(-sorted_desc, -v, side="left")) + 1


def active_nibbles(x):
    n = 0
    for pos in range(4):
        if (int(x) >> (4 * pos)) & 0xF:
            n += 1
    return n


def summarize(values, name):
    vals = [int(x) for x in values]
    if not vals:
        return {"arm": name, "n": 0}
    v = np.asarray([m4[x] for x in vals], dtype=np.float64)
    ranks = np.asarray([rank_of(x) for x in vals], dtype=np.int64)
    nib = np.asarray([active_nibbles(x) for x in vals], dtype=np.int64)
    top = float(v.max())
    return {
        "arm": name,
        "n": len(vals),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "max": top,
        "max_ratio_to_global_best": float(top / best),
        "count_ge_p95": int((v >= thr95).sum()),
        "count_ge_p99": int((v >= thr99).sum()),
        "count_ge_p999": int((v >= thr999).sum()),
        "best_rank": rank_of(vals[int(np.argmax(v))]),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(ranks.mean()),
        "frac_ge_p99": float((v >= thr99).mean()),
        "active_nibble_hist": {str(k): int((nib == k).sum()) for k in (1, 2, 3, 4)},
        "frac_single_nibble": float((nib == 1).mean()),
    }


def parse_proposals(entry):
    out = []
    for p in entry.get("proposals", []):
        s = str(p).strip()
        if s.lower().startswith("0x"):
            s = s[2:]
        try:
            x = int(s, 16)
        except ValueError:
            continue
        if 0 < x < 65536:
            out.append(x)
    return out


def arm_key(model):
    m = str(model).lower()
    if "deepseek" in m:
        return "llm_ds"
    if "minimax" in m or "m3" in m or "m4" in m:
        return "llm_m31"
    return "llm_other"


def exact_permutation_test(a, b):
    """两样本均值差的精确置换检验：穷举全部 C(n+m, n) 种分组"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    pooled = np.concatenate([a, b])
    total = len(pooled)
    if n < 2 or len(b) < 2:
        return None
    obs = float(a.mean() - b.mean())
    n_perm = 0
    n_ge_abs = 0
    n_ge_obs = 0
    for combo in itertools.combinations(range(total), n):
        mask = np.zeros(total, dtype=bool)
        mask[list(combo)] = True
        d = float(pooled[mask].mean() - pooled[~mask].mean())
        n_perm += 1
        if abs(d) >= abs(obs) - 1e-15:
            n_ge_abs += 1
        if d >= obs - 1e-15:
            n_ge_obs += 1
    return {
        "n_a": int(n),
        "n_b": int(len(b)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": obs,
        "n_permutations": int(n_perm),
        "p_two_sided": float(n_ge_abs / n_perm),
        "p_one_sided_a_ge_b": float(n_ge_obs / n_perm),
    }


order = np.argsort(-dist, kind="stable") + 1  # 非零差分下标，按 m4 降序（稳定排序固定并列次序）
top10 = [
    {"rank": i + 1, "delta_in": "0x%04X" % int(idx), "m4": float(m4[int(idx)]),
     "m3": float(m3[int(idx)]), "active_nibbles": active_nibbles(int(idx))}
    for i, idx in enumerate(order[:10])
]
top10_set = set(int(i) for i in order[:10])
best_idx = int(order[0])

# --- LLM 臂 ---
llm_path = os.path.join(RES, "llm_proposals.json")
entries = []
if os.path.exists(llm_path):
    with open(llm_path, encoding="utf-8") as f:
        entries = json.load(f)

excluded = []
by_arm = {}
arm_models = {}
samples = []
for e in entries:
    if e.get("used_tools"):
        excluded.append(e.get("sample_id"))
        continue
    model = str(e.get("model", "unknown"))
    key = arm_key(model)
    arm_models.setdefault(key, set()).add(model)
    props = parse_proposals(e)
    uniq = sorted(set(props))
    by_arm.setdefault(key, []).extend(props)
    if uniq:
        vals = np.asarray([m4[x] for x in uniq], dtype=np.float64)
        nib = np.asarray([active_nibbles(x) for x in uniq], dtype=np.int64)
        hits = sum(1 for x in uniq if x in top10_set)
        samples.append({
            "sample_id": e.get("sample_id"),
            "model": model,
            "arm": key,
            "n_raw": len(props),
            "n_unique": len(uniq),
            "best": float(vals.max()),
            "best_rank": min(rank_of(x) for x in uniq),
            "top10_hits": int(hits),
            "count_ge_p99": int((vals >= thr99).sum()),
            "count_ge_p999": int((vals >= thr999).sum()),
            "hit_top10": bool(hits > 0),
            "all_ge_p99": bool((vals >= thr99).all()),
            "proposed_global_best": bool(best_idx in set(uniq)),
            "frac_single_nibble": float((nib == 1).mean()),
        })

# 每个样本的原始提议序列（用于检测完全相同的重复样本）
sample_props = []
for e in entries:
    if e.get("used_tools"):
        continue
    props_ = parse_proposals(e)
    if props_:
        sample_props.append(props_)


def dup_stats(indices):
    """统计完全相同的重复样本：样本不独立时，显著性检验不成立"""
    seen = {}
    dups = []
    for i in indices:
        sig = json.dumps(sample_props[i])
        if sig in seen:
            dups.append({"sample_id": samples[i]["sample_id"], "same_as": samples[seen[sig]]["sample_id"]})
        else:
            seen[sig] = i
    return {"n_samples": len(indices), "distinct_proposal_sets": len(seen), "duplicates": dups}


m31_idx = [i for i, s in enumerate(samples) if s["arm"] == "llm_m31"]
ds_idx = [i for i, s in enumerate(samples) if s["arm"] == "llm_ds"]
dup_m31 = dup_stats(m31_idx)
dup_ds = dup_stats(ds_idx)

arms = {}
arms["llm_m31"] = summarize(sorted(set(by_arm.get("llm_m31", []))), "llm_m31")
arms["llm_ds"] = summarize(sorted(set(by_arm.get("llm_ds", []))), "llm_ds")
arms["llm_other"] = summarize(sorted(set(by_arm.get("llm_other", []))), "llm_other")
arms["llm_all"] = summarize(sorted(set(sum(by_arm.values(), []))), "llm_all")

# --- 随机基线 ---
rng = np.random.default_rng(20260409)
rand_vals = [int(x) for x in rng.integers(1, 65536, size=300)]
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

arm_vals = {
    "llm_m31": sorted(set(by_arm.get("llm_m31", []))),
    "llm_ds": sorted(set(by_arm.get("llm_ds", []))),
    "llm_other": sorted(set(by_arm.get("llm_other", []))),
    "llm_all": sorted(set(sum(by_arm.values(), []))),
    "random": rand_vals,
    "nibble": nib,
    "hill": hill_final,
}
coverage = {k: sum(1 for x in v if int(x) in top10_set) for k, v in arm_vals.items()}
best_proposed = {k: bool(best_idx in set(int(x) for x in v)) for k, v in arm_vals.items()}

# --- 模型间比较（单样本口径 + 精确置换检验）---
s_m31 = [s for s in samples if s["arm"] == "llm_m31"]
s_ds = [s for s in samples if s["arm"] == "llm_ds"]
perm_applicable = (not dup_m31["duplicates"]) and (not dup_ds["duplicates"])
perm = {"applicable": bool(perm_applicable), "reason": None}
if not perm_applicable:
    perm["reason"] = "存在完全相同的重复样本（llm_m31 %d 个、llm_ds %d 个），样本不独立，显著性检验不成立" % (
        len(dup_m31["duplicates"]), len(dup_ds["duplicates"]))
if s_m31 and s_ds:
    perm["descriptive"] = {
        "m31_mean_best": float(np.mean([s["best"] for s in s_m31])),
        "ds_mean_best": float(np.mean([s["best"] for s in s_ds])),
        "m31_mean_top10_hits": float(np.mean([s["top10_hits"] for s in s_m31])),
        "ds_mean_top10_hits": float(np.mean([s["top10_hits"] for s in s_ds])),
        "m31_distinct_proposal_sets": dup_m31["distinct_proposal_sets"],
        "ds_distinct_proposal_sets": dup_ds["distinct_proposal_sets"],
    }
    if perm_applicable:
        perm["per_sample_best"] = exact_permutation_test([s["best"] for s in s_m31], [s["best"] for s in s_ds])
        perm["per_sample_top10_hits"] = exact_permutation_test([s["top10_hits"] for s in s_m31], [s["top10_hits"] for s in s_ds])

def binary_summary(rows):
    if not rows:
        return {"n_samples": 0}
    return {
        "n_samples": len(rows),
        "samples_hitting_top10": sum(1 for r in rows if r["hit_top10"]),
        "samples_all_ge_p99": sum(1 for r in rows if r["all_ge_p99"]),
        "samples_proposing_global_best": sum(1 for r in rows if r["proposed_global_best"]),
        "mean_top10_hits": float(np.mean([r["top10_hits"] for r in rows])),
        "mean_best": float(np.mean([r["best"] for r in rows])),
        "mean_frac_single_nibble": float(np.mean([r["frac_single_nibble"] for r in rows])),
    }

binary = {
    "llm_m31": binary_summary(s_m31),
    "llm_ds": binary_summary(s_ds),
}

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
    "arm_models": {k: sorted(v) for k, v in arm_models.items()},
    "llm_excluded_samples": excluded,
    "top10_coverage": coverage,
    "global_best_proposed_by_arm": best_proposed,
    "llm_samples": samples,
    "binary_judgments": binary,
    "duplicate_samples": {"llm_m31": dup_m31, "llm_ds": dup_ds},
    "model_comparison_permutation": perm,
    "top10": top10,
}

with open(os.path.join(RES, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

lines = []
lines.append("## 各臂汇总（去重后）")
lines.append("")
lines.append("| 臂 | n | 均值 | 中位数 | 最大值 | 占全局最优 | >=p99 | >=p99.9 | 最佳值名次 | 提议中位名次 | 单 nibble 占比 |")
lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for key in ("llm_m31", "llm_ds", "llm_other", "llm_all", "random", "nibble", "hill"):
    a = arms[key]
    if a.get("n", 0) == 0:
        continue
    lines.append("| %s | %d | %.4g | %.4g | %.4g | %.1f%% | %d | %d | #%d | %.0f | %.0f%% |" % (
        key, a["n"], a["mean"], a["median"], a["max"],
        a["max_ratio_to_global_best"] * 100.0, a["count_ge_p99"], a["count_ge_p999"],
        a["best_rank"], a["median_rank"], a["frac_single_nibble"] * 100.0))
lines.append("")
lines.append("穷举前 10 命中数：" + "，".join("%s %d/10" % (k, coverage[k]) for k in arm_vals if arm_vals[k]))
if not any(best_proposed.values()):
    lines.append("全局最优 %s（m4=%.6g）未被任何一臂提出。" % (top10[0]["delta_in"], top10[0]["m4"]))
lines.append("")
lines.append("## 单样本口径")
lines.append("")
lines.append("| 样本 | 模型 | 去重后 n | 最佳值 | 最佳值名次 | 命中前 10 | >=p99.9 | 单 nibble 占比 |")
lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
for s in samples:
    lines.append("| #%s | %s | %d | %.4g | #%d | %d | %d | %.0f%% |" % (
        s["sample_id"], s["model"], s["n_unique"], s["best"], s["best_rank"],
        s["top10_hits"], s["count_ge_p999"], s["frac_single_nibble"] * 100.0))
lines.append("")
lines.append("## 二元可判定口径（按模型）")
lines.append("")
lines.append("| 模型臂 | 样本数 | 命中前 10 的样本 | 全部提议 >=p99 的样本 | 提出全局最优的样本 | 平均命中前 10 个数 |")
lines.append("| --- | --- | --- | --- | --- | --- |")
for key in ("llm_m31", "llm_ds"):
    b = binary[key]
    if b.get("n_samples", 0) == 0:
        continue
    lines.append("| %s | %d | %d | %d | %d | %.2f |" % (
        key, b["n_samples"], b["samples_hitting_top10"], b["samples_all_ge_p99"],
        b["samples_proposing_global_best"], b["mean_top10_hits"]))
lines.append("")
if s_m31 and s_ds:
    lines.append("## 模型间比较（单样本口径，llm_m31 vs llm_ds）")
    lines.append("")
    d = perm.get("descriptive", {})
    lines.append("- 单样本最佳值均值：%.6g vs %.6g" % (d.get("m31_mean_best", 0.0), d.get("ds_mean_best", 0.0)))
    lines.append("- 单样本命中前 10 个数均值：%.2f vs %.2f" % (d.get("m31_mean_top10_hits", 0.0), d.get("ds_mean_top10_hits", 0.0)))
    lines.append("- 去重后的提议集合数：%d / %d vs %d / %d" % (
        d.get("m31_distinct_proposal_sets", 0), len(s_m31),
        d.get("ds_distinct_proposal_sets", 0), len(s_ds)))
    if perm.get("applicable"):
        for name, label in (("per_sample_best", "单样本最佳值"), ("per_sample_top10_hits", "单样本命中前 10 个数")):
            t = perm.get(name)
            if not t:
                continue
            lines.append("- %s 的精确置换检验：均值 %.6g vs %.6g，差 %.6g，穷举 %d 种分组，双侧 p=%.4f，单侧 p=%.4f" % (
                label, t["mean_a"], t["mean_b"], t["diff"], t["n_permutations"],
                t["p_two_sided"], t["p_one_sided_a_ge_b"]))
    else:
        lines.append("- 精确置换检验：**不适用**。%s" % perm.get("reason"))
    lines.append("")
lines.append("## 结构解剖：活跃 nibble 个数分布")
lines.append("")
lines.append("| 臂 | 1 个 | 2 个 | 3 个 | 4 个 |")
lines.append("| --- | --- | --- | --- | --- |")
for key in ("llm_m31", "llm_ds", "llm_all", "random", "nibble", "hill"):
    a = arms[key]
    if a.get("n", 0) == 0:
        continue
    h = a["active_nibble_hist"]
    lines.append("| %s | %d | %d | %d | %d |" % (key, h["1"], h["2"], h["3"], h["4"]))
lines.append("")
lines.append("穷举前 10 的活跃 nibble 个数：" + "，".join("%s=%d" % (t["delta_in"], t["active_nibbles"]) for t in top10))
lines.append("")
lines.append("## 穷举最优 10 个输入差分")
lines.append("")
for t in top10:
    lines.append("- %s  m4=%.6g  m3=%.6g  活跃 nibble=%d" % (t["delta_in"], t["m4"], t["m3"], t["active_nibbles"]))

with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("")
print("分布: n=%d median=%.4g p95=%.4g p99=%.4g max=%.4g (max/median=%.1f)" % (
    dist.size, np.median(dist), thr95, thr99, best, best / np.median(dist)))
