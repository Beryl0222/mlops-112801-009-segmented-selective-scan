"""续流与身份契约：模型指纹、流/组、帧位置、前缀链接与未决区间。"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import unittest

import numpy as np

import ssm_swap as ss
from ssm_swap.errors import IdentityMismatchError, IncompatibleSpliceError
from ssm_swap.events import UNKNOWN

from test_scan_contract import make_model, observed, sequential_states


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.events = [observed(f, seed=11) for f in range(40)]

    def test_online_continuation_matches_one_shot_batch(self):
        requests = {("s", "g"): list(range(40))}
        one_shot = ss.run_scan(self.model, self.events,
                               requested_frames=requests, chunk_sizes=(13,))
        # 切成三段在线续流。
        cuts = [(0, 12), (12, 26), (26, 40)]
        entry = None
        online_states = {}
        for lo, hi in cuts:
            strip = self.events[lo:hi]
            if entry is None:
                result = ss.run_scan(
                    self.model, strip,
                    requested_frames={("s", "g"): [e.frame for e in strip]},
                    chunk_sizes=(4,),
                )
            else:
                result = ss.continue_stream(
                    self.model, entry, strip,
                    requested_frames={("s", "g"): [e.frame for e in strip]},
                    chunk_sizes=(4,),
                )
            for r in result.frames:
                online_states[r.frame] = r.state
            entry = result.continuation("s", "g")
        ref = sequential_states(self.model, self.events)
        for frame, expected in ref.items():
            self.assertTrue(np.allclose(online_states[frame], expected, rtol=1e-12, atol=1e-14))
        # 最终续流边界与一次性批量一致（前缀只依赖事件链路，不依赖切块）。
        batch_entry = one_shot.continuation("s", "g")
        self.assertEqual(entry.next_frame, batch_entry.next_frame)
        self.assertEqual(entry.prefix, batch_entry.prefix)
        self.assertTrue(np.allclose(entry.state, batch_entry.state, rtol=1e-12))
        # 相邻在线段之间必须能通过严格拼接检查。
        self.assertEqual(ss.splice_results(self.model, entry, batch_entry), batch_entry)

    def test_cannot_continue_across_pending_interval(self):
        events = [observed(f, seed=12) for f in range(8)]
        first = ss.run_scan(self.model, events[:4],
                            requested_frames={("s", "g"): [3]}, chunk_sizes=(2,))
        entry = first.continuation("s", "g")  # next_frame = 4
        # 新条带从帧 6 开始，跳过了帧 4/5。
        gap = [observed(f, seed=13) for f in range(6, 9)]
        plans, pending = ss.plan_segments(gap, self.model, entries={("s", "g"): entry})
        # 缺帧 4/5 登记为 pending；其后的 6-8 在 reset 之前同样不可认证。
        self.assertEqual(pending[("s", "g")][:2], [4, 5])
        self.assertTrue({6, 7, 8}.issubset(pending[("s", "g")]))
        # 直接用 run_scan 带入口，验证跨越未决区间的帧不会被确认。
        result = ss.run_scan(
            self.model, gap,
            requested_frames={("s", "g"): [6, 7, 8]}, chunk_sizes=(2,),
            entries={("s", "g"): entry},
        )
        self.assertTrue(all(not r.certified for r in result.frames))
        # 没有可认证续流状态被产出给这个组。
        self.assertNotIn(("s", "g"), result.continuations)

    def test_unknown_frame_blocks_early_completion_but_reset_frees_later_segment(self):
        events = [observed(f, seed=14) for f in range(10)]
        events[3] = ss.Event("T", "s", "g", 3, UNKNOWN)
        events.insert(7, ss.Event("T", "s", "g", 6, ss.RESET))
        plans, pending = ss.plan_segments(events, self.model)
        # 早先段仍缺帧 3，不能宣布完整；reset 后段独立可用。
        self.assertIn(3, pending[("s", "g")])
        later = next(p for p in plans if p.opened_by_reset)
        self.assertGreaterEqual(later.events[0].frame, 7)
        result = ss.run_scan(
            self.model, events,
            requested_frames={("s", "g"): [2, 4, 7, 9]}, chunk_sizes=(2,),
        )
        status = {r.frame: r.certified for r in result.frames}
        self.assertTrue(status[2])
        self.assertFalse(status[4])
        self.assertTrue(status[7])
        self.assertTrue(status[9])

    def test_model_identity_mismatch_rejected_even_with_same_width(self):
        other = make_model("U")
        # 改一个 pole 使指纹不同，宽度保持一致。
        other = ss.SSMModel("U", [ss.SSMGroup(
            "g", poles=np.array([-0.9 + 1.1j, -2.5 + 0j, -1e-9 + 0j]),
            initial=self.model.group("g").initial.copy())])
        first = ss.run_scan(self.model, self.events[:5],
                            requested_frames={("s", "g"): [4]}, chunk_sizes=(2,))
        entry = first.continuation("s", "g")
        with self.assertRaises(IdentityMismatchError):
            ss.continue_stream(other, entry, self.events[5:10], chunk_sizes=(2,))

    def test_stream_identity_mismatch_rejected(self):
        first = ss.run_scan(self.model, self.events[:5],
                            requested_frames={("s", "g"): [4]}, chunk_sizes=(2,))
        entry = first.continuation("s", "g")
        foreign = [ss.Event(e.model, "other", e.group, e.frame, e.kind,
                            dt=e.dt, drive=e.drive, output=e.output, gate=e.gate)
                   for e in self.events[5:10]]
        with self.assertRaises(ss.IdentityMismatchError):
            ss.continue_stream(self.model, entry, foreign, chunk_sizes=(2,))

    def test_non_adjacent_position_rejected(self):
        first = ss.run_scan(self.model, self.events[:5],
                            requested_frames={("s", "g"): [4]}, chunk_sizes=(2,))
        entry = first.continuation("s", "g")
        with self.assertRaises(IncompatibleSpliceError):
            ss.continue_stream(self.model, entry, self.events[6:10], chunk_sizes=(2,))

    def test_state_roundtrip_preserves_identity_and_values(self):
        first = ss.run_scan(self.model, self.events[:6],
                            requested_frames={("s", "g"): [5]}, chunk_sizes=(3,))
        entry = first.continuation("s", "g")
        restored = ss.ContinuationState.from_dict(entry.to_dict())
        self.assertEqual(restored.model_fingerprint, entry.model_fingerprint)
        self.assertEqual(restored.prefix, entry.prefix)
        self.assertEqual(restored.next_frame, entry.next_frame)
        self.assertTrue(np.array_equal(restored.state, entry.state))
        second = ss.continue_stream(
            self.model, restored, self.events[6:12],
            requested_frames={("s", "g"): [e.frame for e in self.events[6:12]]},
            chunk_sizes=(3,),
        )
        ref = sequential_states(self.model, self.events[:12])
        got = {r.frame: r.state for r in second.frames}
        for frame in range(6, 12):
            self.assertTrue(np.allclose(got[frame], ref[frame], rtol=1e-12))

    def test_cannot_splice_distinct_prefixes(self):
        a = ss.run_scan(self.model, self.events[:5],
                        requested_frames={("s", "g"): [4]}, chunk_sizes=(2,))
        b = ss.run_scan(self.model, self.events[:5],
                        requested_frames={("s", "g"): [4]}, chunk_sizes=(3,))
        entry_a = a.continuation("s", "g")
        entry_b = b.continuation("s", "g")
        # 同一切分契约下前缀应当一致，可拼接；构造被篡改前缀则拒绝。
        ss.splice_results(self.model, entry_a, entry_b)
        tampered = ss.ContinuationState(
            entry_b.model_fingerprint, entry_b.model_name, entry_b.stream,
            entry_b.group, entry_b.next_frame, "deadbeef" * 4, entry_b.state,
        )
        with self.assertRaises(IncompatibleSpliceError):
            ss.splice_results(self.model, entry_a, tampered)


if __name__ == "__main__":
    unittest.main()
