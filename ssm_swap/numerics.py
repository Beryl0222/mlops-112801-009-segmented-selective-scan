"""对角 SSM 的数值核。

单帧（分段常值输入）精确转移：

    x_after = exp(pole*dt) * x_before + B(pole, dt) * drive
    B(pole, dt) = (exp(pole*dt) - 1) / pole          (pole != 0)
    B(0, dt)    = dt

全部计算在 binary64 下进行（输入的 binary16 在入口已提升）。
为避免长时间差与近零 pole 下的溢出和消减误差：

* 衰减因子的实部被夹到可表示的最小正规数，长时间差只会得到 0，不会溢出/产生 NaN；
* B 用 expm1 求值，pole*dt 很小时切换为泰勒级数，避免 (exp(z)-1)/z 的消减；
* 高精度参考走 binary128（平台可用时），用于顺序值核验。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

COMPLEX_DT = np.complex128
REAL_DT = np.float64

# 小于该阈值的 |pole*dt| 走泰勒级数，避开 expm1 之后再除的消减。
_SERIES_THRESHOLD = 1e-2
# 实部低于该值的衰减因子直接归零（最小正规 binary64 约 2.2e-308）。
_UNDERFLOW_FLOOR = np.log(np.nextafter(np.float64(0.0), np.float64(1.0)))


def decay_factor(poles: np.ndarray, dt: float) -> np.ndarray:
    """返回 exp(pole*dt)，长时距下干净地衰减到 0 而非下溢抖动。"""
    z = poles * np.float64(dt)
    a = np.empty_like(z)
    big = z.real <= _UNDERFLOW_FLOOR
    a[big] = 0.0
    if np.any(~big):
        a[~big] = np.exp(z[~big])
    return a


def injection_coeff(poles: np.ndarray, dt: float) -> np.ndarray:
    """返回 B(pole, dt)，pole 为零取 dt，近零走级数。"""
    z = poles * np.float64(dt)
    out = np.empty_like(z)

    exact = np.abs(z) >= _SERIES_THRESHOLD
    if np.any(exact):
        # 实部极负时 expm1 饱和到 -1，不会溢出；pole 非零（|z| 已足够大）。
        out[exact] = np.expm1(z[exact]) / poles[exact]

    small = ~exact
    if np.any(small):
        # expm1(z)/z = 1 + z/2! + z^2/3! + ...，pole=0 时自然给出 dt。
        zs = z[small]
        term = np.ones_like(zs)
        total = np.ones_like(zs)
        for k in range(1, 18):
            term = term * zs / (k + 1)
            total = total + term
            if np.all(np.abs(term) <= 1e-18 * np.abs(total)):
                break
        out[small] = total * np.float64(dt)
    return out


def step(
    poles: np.ndarray,
    state: np.ndarray,
    dt: float,
    drive: Optional[np.ndarray] = None,
) -> np.ndarray:
    """一帧分段常值转移；drive 为 None 即 elapse（纯演化）。"""
    a = decay_factor(poles, dt)
    nxt = a * state
    if drive is not None:
        nxt = nxt + injection_coeff(poles, dt) * drive
    return nxt


def compose(left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray]):
    """仿射映射复合。

    两个映射都作用于对角状态空间：x -> A x + b。
    先 left 后 right 的复合映射为 (A_r*A_l, A_r*b_l + b_r)。
    结合律成立，因此分块扫描与逐帧顺序结果一致（误差目标内）。
    """
    a_l, b_l = left
    a_r, b_r = right
    return a_r * a_l, a_r * b_l + b_r


def identity_map(width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.ones(width, dtype=COMPLEX_DT), np.zeros(width, dtype=COMPLEX_DT)


def readout(poles: np.ndarray, state: np.ndarray, output: np.ndarray, gate: float) -> float:
    """gate * Σ Re(output·x_after)；共轭对贡献两份，实 pole 一份。"""
    terms = np.real(output * state)
    weights = np.where(poles.imag == 0.0, 1.0, 2.0)
    return float(gate * np.sum(weights * terms))


# --------------------------------------------------------------------------- #
# 高精度顺序参考（binary128，平台不支持时回退 binary64）
# --------------------------------------------------------------------------- #

def _ld(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.clongdouble)


def reference_sequential(
    poles: np.ndarray,
    initial: np.ndarray,
    frames: Sequence[tuple[float, Optional[np.ndarray]]],
) -> np.ndarray:
    """按帧顺序递推的高精度参考，返回每帧之后的状态（complex128 视图）。

    frames 元素为 (dt, drive)；drive=None 表示纯演化。
    遇到 reset/unknown 由调用方分段后再调用本函数。
    """
    p = _ld(poles)
    x = _ld(initial)
    outs = []
    for dt, drive in frames:
        z = p * np.longdouble(dt)
        a = np.exp(z)
        if drive is None:
            x = a * x
        else:
            d = _ld(drive)
            with np.errstate(divide="ignore", invalid="ignore"):
                b = np.expm1(z) / p
            zero = p == 0
            if np.any(zero):
                b[zero] = np.longdouble(dt)
            x = a * x + b * d
        outs.append(np.asarray(x, dtype=np.complex128))
    return np.stack(outs) if outs else np.empty((0, poles.shape[0]), dtype=np.complex128)


def reference_readout(
    poles: np.ndarray, state: np.ndarray, output: np.ndarray, gate: float
) -> float:
    p = np.asarray(poles, dtype=np.clongdouble)
    x = np.asarray(state, dtype=np.clongdouble)
    o = np.asarray(output, dtype=np.clongdouble)
    terms = np.real(o * x)
    weights = np.where(np.asarray(p).imag == 0.0, np.longdouble(1), np.longdouble(2))
    return float(np.sum(weights * terms) * np.longdouble(gate))


def error_metrics(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """返回 (最大绝对误差, 最大相对误差)，相对误差按 |expected| 归一。"""
    expected = np.asarray(expected, dtype=np.complex128)
    actual = np.asarray(actual, dtype=np.complex128)
    diff = np.abs(expected - actual)
    denom = np.maximum(np.abs(expected), 1e-300)
    return float(np.max(diff)), float(np.max(diff / denom))


def within_contract(abs_err: float, rel_err: float, abs_tol: float = 1e-8,
                    rel_tol: float = 1e-7) -> bool:
    """约定数值目标：绝对 1e-8、相对 1e-7（逐分量，任一通过即视为满足）。"""
    return abs_err <= abs_tol or rel_err <= rel_tol
