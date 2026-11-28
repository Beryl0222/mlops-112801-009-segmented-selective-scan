"""扫描引擎契约：分块等价、段切分、pending/reset、读出位置。"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import ssm_swap as ss
from ssm_swap import numerics as nm
from ssm_swap.events import ELAPSE, OBSERVED, RESET, UNKNOWN
from ssm_swap.scan import plan_segments

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "stream_state.json"


def make_model(name: str = "T"):
    group = ss.SSMGroup(
        id="g",
        poles=np.array([-0.7 + 1.1j, -2.5 + 0j, -1e-9 + 0j]),
        initial=np.array([0.5 - 0.25j, 1.0 + 0j, 0.0 + 0j]),
    )
    return ss.SSMModel(name, [group])


def observed(frame, dt=0.2, stream="s", group="g", model="T", seed=0):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, frame])))
    width = 3
    drive = rng.normal(size=width) + 1j * np.array([*rng.normal(size=2), 0.0])
    output = rng.normal(size=width) + 1j * np.array([*rng.normal(size=2), 0.0])
    return ss.Event(model=model, stream=stream, group=group, frame=frame,
                    kind=OBSERVED, dt=dt, drive=drive, output=output,
                    gate=float(rng.uniform(0.2, 1.0)))


def sequential_states(model, events, initial=None):
    """朴素逐帧顺序参考，处理 reset/elapse/observed。"""
    group = model.group("g")
    x = group.initial.copy() if initial is None else initial.copy()
    out = {}
    for e in sorted(events, key=lambda e: e.frame):
        if e.kind == RESET:
            x = group.initial.copy()
            out[e.frame] = x.copy()
        elif e.kind == ELAPSE:
            x = nm.step(group.poles, x, e.dt, None)
            out[e.frame] = x.copy()
        elif e.kind == OBSERVED:
            x = nm.step(group.poles, x, e.dt, e.drive)
            out[e.frame] = x.copy()
    return out


class ScanContractTest(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.events = [observed(f, seed=1) for f in range(120)]
        # 帧 40 替换为长时间差 elapse，避免同帧两个事件。
        self.events[40] = ss.Event("T", "s", "g", 40, ELAPSE, dt=4096.0)

    def test_chunking_matches_sequential_and_parallel(self):
        ref = sequential_states(self.model, self.events)
        requests = {("s", "g"): list(range(120))}
        serial = ss.run_scan(self.model, self.events, requested_frames=requests,
                             chunk_sizes=(7,))
        parallel = ss.run_scan(
            self.model, self.events, requested_frames=requests, chunk_sizes=(7,),
            executor=ThreadPoolExecutor(max_workers=4),
        )
        # 多块被真实拆分。
        self.assertGreater(len(serial.chunk_records), 10)
        for result in (serial, parallel):
            by_frame = {r.frame: r.state for r in result.frames}
            for frame, expected in ref.items():
                self.assertTrue(np.allclose(by_frame[frame], expected, rtol=1e-12, atol=1e-14),
                                f"帧 {frame} 分块与顺序结果不一致")
            # 读出与逐帧重算一致。
            for r in result.frames:
                event = next((e for e in self.events
                              if e.frame == r.frame and e.kind == OBSERVED), None)
                if event is None:
                    self.assertIsNone(r.readout)
                    continue
                manual = nm.readout(self.model.group("g").poles, by_frame[r.frame],
                                    event.output, event.gate)
                self.assertAlmostEqual(r.readout, manual, places=12)

    def test_alternative_chunk_partitions_give_same_continuation(self):
        requests = {("s", "g"): [119]}
        small = ss.run_scan(self.model, self.events, requested_frames=requests, chunk_sizes=(3,))
        big = ss.run_scan(self.model, self.events, requested_frames=requests, chunk_sizes=(64,))
        mixed = ss.run_scan(self.model, self.events, requested_frames=requests,
                            chunk_sizes=(5, 11, 2))
        states = [r.continuation("s", "g").state for r in (small, big, mixed)]
        self.assertTrue(np.allclose(states[0], states[1], rtol=1e-12))
        self.assertTrue(np.allclose(states[1], states[2], rtol=1e-12))

    def test_unknown_breaks_certification_until_reset(self):
        events = [observed(f, seed=2) for f in range(6)]
        events[2] = ss.Event("T", "s", "g", 2, UNKNOWN)
        events.append(ss.Event("T", "s", "g", 6, RESET))
        events.extend(observed(f, seed=3) for f in range(7, 10))
        plans, pending = plan_segments(events, self.model)
        # unknown 之后到 reset 之前的帧 3/4/5 不可认证；reset 后 7-9 独立可认证。
        self.assertIn(2, pending[("s", "g")])
        self.assertTrue({3, 4, 5}.issubset(set(pending[("s", "g")])))
        reset_seg = next(p for p in plans if p.opened_by_reset)
        self.assertEqual([e.frame for e in reset_seg.events], [7, 8, 9])
        result = ss.run_scan(
            self.model, events,
            requested_frames={("s", "g"): [1, 2, 4, 7, 9]},
            chunk_sizes=(2,),
        )
        status = {r.frame: r.certified for r in result.frames}
        self.assertTrue(status[1])
        self.assertFalse(status[2])
        self.assertFalse(status[4])
        self.assertTrue(status[7])
        self.assertTrue(status[9])

    def test_filled_unknown_restores_earlier_segment_continuity(self):
        events = [observed(f, seed=4) for f in range(5)]
        events[2] = ss.Event("T", "s", "g", 2, UNKNOWN)
        broken = ss.run_scan(self.model, events,
                             requested_frames={("s", "g"): [3]}, chunk_sizes=(2,))
        self.assertFalse(any(r.certified and r.frame == 3 for r in broken.frames))
        # 补齐帧 2 后，整条链路重新可认证。
        filled = events.copy()
        filled[2] = observed(2, seed=9)
        whole = ss.run_scan(self.model, filled,
                            requested_frames={("s", "g"): [0, 2, 3, 4]}, chunk_sizes=(2,))
        self.assertTrue(all(r.certified for r in whole.frames))
        ref = sequential_states(self.model, filled)
        got = {r.frame: r.state for r in whole.frames}
        for frame in got:
            self.assertTrue(np.allclose(got[frame], ref[frame], rtol=1e-12))

    def test_reset_segment_independent_of_other_streams(self):
        events_a = [observed(f, stream="a", seed=5) for f in range(4)]
        events_b = [observed(f, stream="b", seed=6) for f in range(4)]
        events_a.append(ss.Event("T", "a", "g", 2, UNKNOWN))
        events_b.append(ss.Event("T", "b", "g", 2, RESET))
        result = ss.run_scan(
            self.model, events_a + events_b,
            requested_frames={("a", "g"): [3], ("b", "g"): [3]},
            chunk_sizes=(2,),
        )
        a = next(r for r in result.frames if r.stream == "a" and r.frame == 3)
        b = next(r for r in result.frames if r.stream == "b" and r.frame == 3)
        self.assertFalse(a.certified)  # a 的 unknown 只截断 a
        self.assertTrue(b.certified)

    def test_elapse_preserves_evolution_only(self):
        events = [observed(0, seed=7)]
        events.append(ss.Event("T", "s", "g", 1, ELAPSE, dt=0.5))
        result = ss.run_scan(self.model, events,
                             requested_frames={("s", "g"): [1]}, chunk_sizes=(2,))
        state0 = sequential_states(self.model, [events[0]])[0]
        expected = nm.step(self.model.group("g").poles, state0, 0.5, None)
        got = next(r for r in result.frames if r.frame == 1)
        self.assertTrue(np.allclose(got.state, expected, rtol=1e-13))
        self.assertIsNone(got.readout)

    def test_fixture_end_to_end_positions_and_readouts(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        results = ss.run_exchange(payload)
        red = results["X/red"]
        certified = {r.frame: r for r in red.frames if r.certified}
        self.assertEqual(set(certified), {0, 2, 4})
        # frame 2 是 elapse，没有声学向量但有事件状态。
        self.assertIsNone(certified[2].readout)
        self.assertIsNotNone(certified[2].state)
        # reset 后段以 reset 帧为新锚点，与模型初态段是不同的可认证身份。
        self.assertIsNone(red.segments[0].reset_frame)
        self.assertEqual(red.segments[1].reset_frame, 3)
        models = ss.load_models(payload)
        anchor_prefix = ss.state.segment_prefix(
            models["X"].fingerprint, "red", "slow",
            red.segments[1].end_frame, 3,
        )
        self.assertEqual(red.continuations[("red", "slow")].prefix, anchor_prefix)


if __name__ == "__main__":
    unittest.main()
