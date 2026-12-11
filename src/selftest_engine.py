"""引擎自检：概率分布必须归一，且与暴力枚举一致。"""
import sys
import time
import numpy as np
sys.path.insert(0, "src")
from spn import encrypt, PERM, SBOX
from exact_dp import dp_vector, max_dp, best_out, DDT, PLAYER_IDX

rng = np.random.default_rng(1)

# 1) 分布归一性
for rounds in (1, 2, 3, 4):
    for d in (0x0001, 0x1234, 0x8000, 0xFFFF):
        v = dp_vector(d, rounds)
        assert abs(v.sum() - 1.0) < 1e-9, ("not normalized", rounds, hex(d), v.sum())
print("[PASS] 1/2/3/4 轮分布均归一（和为 1）")

# 2) 与经验枚举对照（1 轮应完全一致）
rk = rng.integers(0, 65536, size=1, dtype=np.uint16)
x = rng.integers(0, 65536, size=200000, dtype=np.uint16)
y = encrypt(x, rk, 1)
din = 0x0010
dout = y ^ encrypt(x ^ din, rk, 1)
counts = np.bincount(dout, minlength=65536) / len(x)
v1 = dp_vector(din, 1)
err = np.abs(counts - v1).max()
print("[INFO] 1 轮经验 vs 精确 最大绝对误差 = %.5f（采样 20 万对，理论期望约 0.002）" % err)
assert err < 0.01, "1-round mismatch"
print("[PASS] 1 轮精确分布与经验枚举一致")

# 3) 计时与信号强度
for rounds in (3, 4, 5):
    t0 = time.time()
    sample = rng.integers(1, 65536, size=300, dtype=np.uint16)
    vals = np.array([max_dp(int(s), rounds) for s in sample])
    dt = time.time() - t0
    print("rounds=%d  max=%.6g  p95=%.6g  median=%.6g  ratio_max/median=%.1f  %.1f ms/次"
          % (rounds, vals.max(), np.percentile(vals, 95), np.median(vals),
             vals.max() / max(np.median(vals), 1e-30), dt / len(sample) * 1000))

idx, p = best_out(0x0010, 4)
print("[INFO] delta_in=0x0010 的 4 轮最佳输出差分 = 0x%04X, p = %.6g" % (idx, p))
