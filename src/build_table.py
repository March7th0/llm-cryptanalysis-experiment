"""穷举全部 65535 个非零输入差分，记录 3 轮与 4 轮的最大精确差分概率。"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from exact_dp import dp_series

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

n = 65536
m3 = np.zeros(n, dtype=np.float64)
m4 = np.zeros(n, dtype=np.float64)
t0 = time.time()

for d in range(1, n):
    series = dp_series(d, 4)
    for k, dist in ((3, series[2]), (4, series[3])):
        dist[0] = 0.0
        if k == 3:
            m3[d] = dist.max()
        else:
            m4[d] = dist.max()
    if d % 5000 == 0:
        print("progress %d/%d  %.1fs" % (d, n, time.time() - t0), flush=True)

np.savez(os.path.join(OUT, "dp_table.npz"), m3=m3, m4=m4)

order = np.argsort(-m4, kind="stable")
with open(os.path.join(OUT, "top200_m4.csv"), "w", encoding="utf-8") as f:
    f.write("rank,delta_in,m4,m3\n")
    for rank, idx in enumerate(order[:200], start=1):
        f.write("%d,0x%04X,%.10g,%.10g\n" % (rank, int(idx), m4[idx], m3[idx]))

print("done in %.1fs" % (time.time() - t0), flush=True)
print("m4 max=%.6g median=%.6g  m3 max=%.6g median=%.6g" % (m4.max(), np.median(m4[1:]), m3.max(), np.median(m3[1:])), flush=True)
