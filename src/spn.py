"""
16-bit SPN 玩具密码：S-box 与 pLayer 取自公开的 PRESENT 规范（CHES 2007），
分组由 64 位缩为 16 位，轮数可配置。每轮都施加 pLayer（与 exact_dp.py 的轮函数一致）。
轮密钥为独立随机 16 位。
"""
import numpy as np

SBOX = np.array(
    [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2],
    dtype=np.uint16,
)
PERM = [(4 * i) % 15 for i in range(15)] + [15]


def sbox_layer(state):
    out = np.zeros_like(state)
    for i in range(4):
        out |= SBOX[(state >> (4 * i)) & 0xF] << (4 * i)
    return out


def player(state):
    out = np.zeros_like(state)
    for i in range(16):
        out |= ((state >> i) & 1) << PERM[i]
    return out


def encrypt(pt, round_keys, rounds):
    s = pt.astype(np.uint16)
    for r in range(rounds):
        s = sbox_layer(s) ^ round_keys[r]
        s = player(s)
    return s
