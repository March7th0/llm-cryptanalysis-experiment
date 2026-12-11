"""标定脚本：用经验采样法估计差分概率，检查信号强度，说明为何改用精确引擎。

对每个输入差分，用固定随机轮密钥加密 n_pairs 对明文，统计输出差分频次，
取非零输出差分中的最大频次作为该输入差分的经验差分概率估计。
采样噪声底约为 1/n_pairs，4 轮时远高于真实中位数，因此评测改用精确引擎。
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spn import encrypt

rng = np.random.default_rng(7)

for rounds in (3, 4):
    for n_pairs in (2048, 4096):
        t0 = time.time()
        rk = rng.integers(0, 65536, size=rounds, dtype=np.uint16)
        sample = rng.integers(1, 65536, size=400, dtype=np.uint16)
        emp = np.empty(len(sample), dtype=np.float64)
        for i, d in enumerate(sample):
            x = rng.integers(0, 65536, size=n_pairs, dtype=np.uint16)
            dout = encrypt(x, rk, rounds) ^ encrypt(x ^ np.uint16(d), rk, rounds)
            counts = np.bincount(dout.astype(np.int64), minlength=65536)
            counts[0] = 0
            emp[i] = counts.max() / n_pairs
        dt = time.time() - t0
        print("rounds=%d n_pairs=%d  max=%.3e  p90=%.3e  median=%.3e  min=%.3e  ratio_max/median=%.1f  time=%.1fs"
              % (rounds, n_pairs, emp.max(), np.percentile(emp, 90), np.median(emp), emp.min(),
                 emp.max() / max(np.median(emp), 1e-12), dt))

tab_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dp_table.npz")
if os.path.exists(tab_path):
    m4 = np.load(tab_path)["m4"][1:]
    print("参考：4 轮精确分布 median=%.3e  p95=%.3e  max=%.3e"
          % (np.median(m4), np.percentile(m4, 95), m4.max()))
print("采样噪声底约为 1/n_pairs：2048 对 -> 4.88e-04，4096 对 -> 2.44e-04")
