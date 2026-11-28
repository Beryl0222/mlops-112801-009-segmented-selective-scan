"""输入校验与交换格式检查（含夹具原有数据检查）。"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
import unittest
from pathlib import Path

import numpy as np

import ssm_swap as ss
from ssm_swap.errors import EventValidationError, WorkspaceExceeded

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "stream_state.json"


class ValidationTest(unittest.TestCase):
    def test_positive_pole_rejected(self):
        with self.assertRaises(EventValidationError):
            ss.SSMGroup("g", poles=np.array([1.0 + 0j]), initial=np.array([0j]))

    def test_real_pole_imaginary_input_rejected(self):
        model = ss.SSMModel("T", [ss.SSMGroup(
            "g", poles=np.array([-1.0 + 0j]), initial=np.array([0j]))])
        raw = {
            "stream": "s", "frame": 0, "group": "g", "kind": "observed",
            "dt": 0.1, "drive": [[1.0, 0.5]], "output": [[1.0, 0.0]], "gate": 1.0,
        }
        with self.assertRaises(EventValidationError):
            ss.build_event(raw, "T", model.group("g"))

    def test_negative_dt_rejected(self):
        model = ss.SSMModel("T", [ss.SSMGroup(
            "g", poles=np.array([-1.0 + 0j]), initial=np.array([0j]))])
        raw = {"stream": "s", "frame": 0, "group": "g", "kind": "elapse", "dt": -1.0}
        with self.assertRaises(EventValidationError):
            ss.build_event(raw, "T", model.group("g"))

    def test_width_mismatch_rejected(self):
        model = ss.SSMModel("T", [ss.SSMGroup(
            "g", poles=np.array([-1.0 + 0j, -2.0 + 0j]), initial=np.zeros(2, complex))])
        raw = {
            "stream": "s", "frame": 0, "group": "g", "kind": "observed",
            "dt": 0.1, "drive": [[1.0, 0.0]], "output": [[1.0, 0.0]], "gate": 1.0,
        }
        with self.assertRaises(EventValidationError):
            ss.build_event(raw, "T", model.group("g"))

    def test_binary16_inputs_promoted_for_compute(self):
        model = ss.SSMModel("T", [ss.SSMGroup(
            "g", poles=np.array([-1.0 + 0j]), initial=np.array([0j]))])
        raw = {
            "stream": "s", "frame": 0, "group": "g", "kind": "observed",
            "dt": 0.1, "drive": [[np.float16(0.1), 0.0]],
            "output": [[np.float16(1.0), 0.0]], "gate": np.float16(1.0),
        }
        event = ss.build_event(raw, "T", model.group("g"))
        self.assertEqual(event.drive.dtype, np.complex128)
        self.assertEqual(event.output.dtype, np.complex128)

    def test_workspace_budget_blocks_oversize(self):
        budget = ss.WorkspaceBudget(limit_bytes=128)
        budget.hold(np.zeros(8, dtype=np.complex128))  # 128 B，恰好不超
        with self.assertRaises(WorkspaceExceeded):
            budget.hold(np.ones(1, dtype=np.complex128))

    def test_fixture_exchange_checks_still_pass(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        models = ss.load_models(payload)
        self.assertNotEqual(models["X"].fingerprint, models["Y"].fingerprint)
        events = ss.events_from_payload(payload, models)
        self.assertEqual(len(events), len(payload["stream_events"]))


if __name__ == "__main__":
    unittest.main()
