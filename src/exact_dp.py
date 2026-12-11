"""
精确差分概率引擎：对 16 位 SPN（PRESENT S-box + PRESENT 风格 pLayer）计算
给定输入差分的完整 k 轮差分分布（长度 65536 的向量，按输出差分索引）。

轮函数 = S-box 层（逐 nibble）+ 轮密钥异或 + pLayer（比特置换），每轮都施加 pLayer。
轮密钥为独立随机异或密钥时，差分概率与密钥无关（标准结论），因此这里给出的是
对密钥取平均后的精确概率，不含采样噪声。

实现要点：把「按 nibble 的 S-box 差分转移」写成 4 次张量收缩，
每次收缩是一次 16x16 的 DDT 矩阵乘法，每轮合计约 4e6 次乘加。

张量轴一律采用 MSB 优先（轴 0 = 最高 nibble），这样 reshape(-1) 得到的下标就是整数差分本身。
"""
import numpy as np

SBOX = np.array(
    [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2],
    dtype=np.uint16,
)
PERM = [(4 * i) % 15 for i in range(15)] + [15]


def sbox_ddt():
    """返回 16x16 差分分布表（概率）：DDT[a][b] = P(S(x) ^ S(x^a) = b)。"""
    ddt = np.zeros((16, 16), dtype=np.float64)
    for a in range(16):
        for x in range(16):
            b = int(SBOX[x] ^ SBOX[x ^ a])
            ddt[a][b] += 1.0 / 16.0
    return ddt


DDT = sbox_ddt()


def _player_scalar(v):
    out = 0
    for i in range(16):
        if (v >> i) & 1:
            out |= 1 << PERM[i]
    return out


# PLAYER_IDX[v] = pLayer(v)：把「S-box 输出差分」映射到「本轮输出差分」
PLAYER_IDX = np.array([_player_scalar(v) for v in range(65536)], dtype=np.int64)


def _contract_nibbles(t):
    """t 轴为 (n3,n2,n1,n0)（MSB 优先的输入差分 nibble），返回轴为 (v3,v2,v1,v0) 的结果。"""
    for i in range(4):
        t = np.moveaxis(t, i, 0)
        rest = t.shape[1:]
        t = np.dot(DDT.T, t.reshape(16, -1)).reshape((16,) + rest)
        t = np.moveaxis(t, 0, i)
    return t


def dp_vector(delta_in, rounds):
    """返回 delta_in 经过 rounds 轮后的精确差分分布（长度 65536，按输出差分索引）。"""
    if not (0 < delta_in < 65536):
        raise ValueError("delta_in must be a nonzero 16-bit value")
    t = np.ones((16, 16, 16, 16), dtype=np.float64)
    for i in range(4):
        a = (delta_in >> (4 * i)) & 0xF
        axis = 3 - i
        shape = [1, 1, 1, 1]
        shape[axis] = 16
        t = t * DDT[a].reshape(shape)
    d = np.zeros(65536, dtype=np.float64)
    d[PLAYER_IDX] = t.reshape(-1)
    for _ in range(rounds - 1):
        t = _contract_nibbles(d.reshape(16, 16, 16, 16))
        d = np.zeros(65536, dtype=np.float64)
        d[PLAYER_IDX] = t.reshape(-1)
    return d


def dp_series(delta_in, rounds):
    """返回 [D_1, ..., D_rounds]：第 k 个元素是 delta_in 经过 k 轮后的精确差分分布。"""
    if not (0 < delta_in < 65536):
        raise ValueError("delta_in must be a nonzero 16-bit value")
    t = np.ones((16, 16, 16, 16), dtype=np.float64)
    for i in range(4):
        a = (delta_in >> (4 * i)) & 0xF
        axis = 3 - i
        shape = [1, 1, 1, 1]
        shape[axis] = 16
        t = t * DDT[a].reshape(shape)
    d = np.zeros(65536, dtype=np.float64)
    d[PLAYER_IDX] = t.reshape(-1)
    out = [d]
    for _ in range(rounds - 1):
        t = _contract_nibbles(d.reshape(16, 16, 16, 16))
        d = np.zeros(65536, dtype=np.float64)
        d[PLAYER_IDX] = t.reshape(-1)
        out.append(d)
    return out


def max_dp(delta_in, rounds):
    """delta_in 的 rounds 轮最大差分概率（对所有非零输出差分取最大）。"""
    d = dp_vector(delta_in, rounds)
    d[0] = 0.0
    return float(d.max())


def best_out(delta_in, rounds):
    """返回 (最佳输出差分, 其概率)。"""
    d = dp_vector(delta_in, rounds)
    d[0] = 0.0
    idx = int(d.argmax())
    return idx, float(d[idx])
