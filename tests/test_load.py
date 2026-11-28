"""长流分块压力场景：真实分块、工作区预算、窗口读出与高精度核验。"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import ssm_swap as ss
from ssm_swap.numerics import reference_sequential
from ssm_swap.synthetic import (
    ELAPSE_PERIOD,
    RESET_PERIOD,
    UNKNOWN_PERIOD,
    LoadConfig,
    SyntheticFrameSource,
    build_load_model,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "stream_state.json"


class LoadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.config = LoadConfig.from_payload(cls.payload, chunk_size=128)
        # 控制总规模以便测试可快速跑完，同时仍远大于单块。
        cls.config.frames = 4096
        cls.config.long_gap_frame = 200
        cls.model = build_load_model(cls.config)

    def test_periodic_event_schedule(self):
        source = SyntheticFrameSource(self.config, self.model, 0)
        self.assertEqual(source.kind_at(RESET_PERIOD), ss.RESET)
        self.assertEqual(source.kind_at(ELAPSE_PERIOD), ss.ELAPSE)
        self.assertEqual(source.kind_at(UNKNOWN_PERIOD), ss.UNKNOWN)
        source.fill(UNKNOWN_PERIOD)
        self.assertEqual(source.kind_at(UNKNOWN_PERIOD), ss.OBSERVED)

    def test_load_runs_in_real_chunks_within_workspace(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            result, budget, info = ss.run_load(
                self.config, self.model, executor=pool, fill_unknown=True
            )
        # 真实拆成多个块、多个 reset 段，而不是一条串行逐帧包装。
        self.assertGreater(info["chunks"], 8)
        self.assertGreater(len(result.segments), 1)
        audit = budget.audit()
        self.assertLessEqual(audit["peak_bytes"], self.config.workspace_bytes)
        # 全帧状态容量远超预算，证明没有保存每帧全状态。
        full = self.config.frames * self.config.streams * self.model.group("pressure").width \
            * np.dtype(np.complex128).itemsize
        self.assertGreater(full, self.config.workspace_bytes)
        self.assertLess(audit["peak_bytes"], full // 4)
        # 窗口输出走 exempt 通道，可观测到独立于活跃工作区的账外计量。
        self.assertGreater(audit["exempt_peak_bytes"], 0)
        self.assertEqual(audit["exempt_current_bytes"], 0)  # 块结束即释放

    def test_window_readouts_certified_and_match_high_precision_reference(self):
        # 取一个 reset 之间、无 unknown 的干净窗口做高精度顺序核验。
        source = SyntheticFrameSource(self.config, self.model, 0)
        lo, hi = 100, 180
        events = next(iter(source.iter_blocks(hi - lo, start=lo, end=hi)))
        group = self.model.group("pressure")
        # 该窗口内不应有 reset/unknown（周期远大于窗口）。
        self.assertTrue(all(e.kind == ss.OBSERVED or e.kind == ss.ELAPSE for e in events))
        # 窗口不在流起点，先给出位于 lo 的续流入口，避免缺帧截断。
        entry = ss.ContinuationState(
            model_fingerprint=self.model.fingerprint, model_name=self.model.name,
            stream="s0", group="pressure", next_frame=lo,
            prefix=ss.state.initial_prefix(self.model.fingerprint, "s0", "pressure"),
            state=group.initial.copy(),
        )
        result = ss.run_scan(
            self.model, events,
            requested_frames={("s0", "pressure"): [e.frame for e in events
                                                    if e.kind == ss.OBSERVED]},
            chunk_sizes=(8, 13, 5),
            entries={("s0", "pressure"): entry},
        )
        frames_ref = [(e.dt, e.drive if e.kind == ss.OBSERVED else None) for e in events]
        ref_states = reference_sequential(group.poles, group.initial, frames_ref)
        by_frame = {r.frame: r for r in result.frames}
        max_abs = 0.0
        for k, event in enumerate(events):
            if event.kind != ss.OBSERVED:
                continue
            r = by_frame[event.frame]
            self.assertTrue(r.certified)
            abs_err = np.max(np.abs(r.state - ref_states[k]))
            max_abs = max(max_abs, abs_err)
            ref_ro = ss.reference_readout(group.poles, ref_states[k], event.output, event.gate)
            self.assertLess(abs(r.readout - ref_ro), 1e-9)
        # 约定绝对误差目标 1e-8。
        self.assertLess(max_abs, 1e-8)

    def test_long_gap_and_near_zero_pole_stay_finite(self):
        source = SyntheticFrameSource(self.config, self.model, 0)
        gap_frame = source.config.long_gap_frame
        events = [
            source._event(gap_frame - 1, np.random.Generator(np.random.PCG64(1))),
            source._event(gap_frame, np.random.Generator(np.random.PCG64(2))),
            source._event(gap_frame + 1, np.random.Generator(np.random.PCG64(3))),
        ]
        entry = ss.ContinuationState(
            model_fingerprint=self.model.fingerprint, model_name=self.model.name,
            stream="s0", group="pressure", next_frame=gap_frame - 1,
            prefix=ss.state.initial_prefix(self.model.fingerprint, "s0", "pressure"),
            state=self.model.group("pressure").initial.copy(),
        )
        result = ss.run_scan(
            self.model, events,
            requested_frames={("s0", "pressure"): [gap_frame - 1, gap_frame, gap_frame + 1]},
            chunk_sizes=(2,),
            entries={("s0", "pressure"): entry},
        )
        for r in result.frames:
            self.assertTrue(r.certified)
            self.assertTrue(np.all(np.isfinite(r.state)))
        near_zero = np.argmin(np.abs(self.model.group("pressure").poles))
        # 近零实 pole 经 4096 秒后仍保留可解释的非零演化，而非被消减为 0。
        state = next(r for r in result.frames if r.frame == gap_frame).state
        self.assertNotAlmostEqual(state[near_zero], 0.0)

    def test_unfilled_unknown_keeps_window_pending(self):
        # 不补齐 unknown：使用覆盖完整 unknown 周期的独立配置（测试主配置帧数较小）。
        cfg = LoadConfig(
            frames=UNKNOWN_PERIOD + 20, streams=2, states=self.config.states,
            seed=self.config.seed, workspace_bytes=self.config.workspace_bytes,
            window_intervals=[], chunk_size=128,
        )
        mdl = build_load_model(cfg)
        result, _, _ = ss.run_load(cfg, mdl, fill_unknown=False, readout_windows=False)
        self.assertTrue(any(result.pending.values()))
        # 直接规划一段含未补齐 unknown 的流，验证后续帧被登记为 pending。
        source = SyntheticFrameSource(cfg, mdl, 0)
        rng = np.random.Generator(np.random.PCG64(0))
        events = [source._event(f, rng) for f in range(UNKNOWN_PERIOD + 5)]
        plans, pending = ss.plan_segments(events, mdl)
        self.assertIn(UNKNOWN_PERIOD, pending[("s0", "pressure")])
        self.assertTrue(
            {UNKNOWN_PERIOD + 1, UNKNOWN_PERIOD + 2}.issubset(pending[("s0", "pressure")])
        )
        # 补齐后同一区间全部可认证。
        source.fill(UNKNOWN_PERIOD)
        events_filled = [source._event(f, rng) for f in range(UNKNOWN_PERIOD + 5)]
        plans2, pending2 = ss.plan_segments(events_filled, mdl)
        self.assertNotIn(("s0", "pressure"), pending2)


if __name__ == "__main__":
    unittest.main()
