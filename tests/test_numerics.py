"""数值核核验：分段常值转移、近零 pole 级数、长时距下溢与读出权重。"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import unittest

import numpy as np

from ssm_swap import numerics as nm


class NumericsTest(unittest.TestCase):
    def test_zero_pole_injection_is_dt(self):
        poles = np.array([0.0 + 0j], dtype=np.complex128)
        b = nm.injection_coeff(poles, 0.25)
        self.assertAlmostEqual(b[0].real, 0.25, places=15)
        self.assertEqual(b[0].imag, 0.0)

    def test_near_zero_pole_matches_series_without_cancellation(self):
        # pole*dt ~ 1e-5：朴素 (exp-1)/pole 会发生消减，级数路径应对齐高精度参考。
        poles = np.array([-3e-9 + 0j])
        dt = 4096.0
        b = nm.injection_coeff(poles, dt)
        p128 = np.clongdouble(poles[0])
        z128 = p128 * np.longdouble(dt)
        expected = np.asarray(np.expm1(z128) / p128, dtype=np.complex128)
        self.assertLess(abs(b[0] - expected), 1e-17)
        # 线性主项 dt 必须保住（消减路径会丢掉它）；二阶项 O(dt^2*pole) 约 0.025。
        self.assertAlmostEqual(b[0].real, dt, delta=0.1)

    def test_long_gap_decays_to_zero_without_overflow(self):
        fast = np.array([-6.0 + 0.25j])
        slow = np.array([-1e-3 + 1.5j])
        a_fast = nm.decay_factor(fast, 4096.0)
        a_slow = nm.decay_factor(slow, 4096.0)
        self.assertTrue(np.all(np.isfinite(a_fast)))
        self.assertTrue(np.all(np.isfinite(a_slow)))
        # 强衰减 pole 干净归零；慢 pole 保留可解释的非零演化。
        self.assertEqual(a_fast[0], 0.0)
        self.assertNotAlmostEqual(a_slow[0], 0.0)
        self.assertLess(abs(a_slow[0]), 1.0)

    def test_step_matches_closed_form_complex(self):
        pole = np.array([-0.5 + 1.2j])
        x0 = np.array([0.75 - 0.4j])
        drive = np.array([1.1 + 0.3j])
        dt = 0.375
        z = pole[0] * dt
        expected = np.exp(z) * x0[0] + np.expm1(z) / pole[0] * drive[0]
        got = nm.step(pole, x0, dt, drive)
        self.assertLess(abs(got[0] - expected), 1e-14)

    def test_compose_associativity(self):
        rng = np.random.Generator(np.random.PCG64(0))
        p = rng.normal(size=4) + 1j * rng.normal(size=4)
        m1 = (np.exp(p), 0.3 * np.ones_like(p))
        m2 = (np.exp(0.5 * p), np.ones_like(p))
        m3 = (np.exp(0.2 * p), -0.7 * np.ones_like(p))
        left = nm.compose(nm.compose(m1, m2), m3)
        right = nm.compose(m1, nm.compose(m2, m3))
        self.assertTrue(np.allclose(left[0], right[0], rtol=1e-12))
        self.assertTrue(np.allclose(left[1], right[1], rtol=1e-12))

    def test_readout_conjugate_pair_counts_twice(self):
        poles = np.array([0.0 + 1.5j, -2.0 + 0j])
        state = np.array([1.0 + 2.0j, 3.0 + 0j])
        output = np.array([0.5 - 1.0j, 2.0 + 0j])
        gate = 0.8
        # 复 pole：Re(output*state) 两份；实 pole：一份。
        pair = np.real(output[0] * state[0])
        single = np.real(output[1] * state[1])
        self.assertAlmostEqual(nm.readout(poles, state, output, gate),
                               gate * (2 * pair + single), places=14)

    def test_high_precision_reference_detects_float64_drift(self):
        poles = np.array([-1e-10 + 0.5j, -3e-9 + 0j])
        initial = np.array([1.0 + 0.0j, 2.0 + 0j])
        frames = [(1.0, np.array([0.1 + 0j, 0.2 + 0j])) for _ in range(2000)]
        ref = nm.reference_sequential(poles, initial, frames)
        # float64 递推
        x = initial.copy()
        seq = []
        for dt, drive in frames:
            x = nm.step(poles, x, dt, drive)
            seq.append(x.copy())
        seq = np.stack(seq)
        abs_err, rel_err = nm.error_metrics(ref, seq)
        # 同量级算子下两者都应远好于契约阈值。
        self.assertTrue(nm.within_contract(abs_err, rel_err))
        self.assertLess(abs_err, 1e-10)


if __name__ == "__main__":
    unittest.main()
