import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "fixtures" / "stream_state.json"
        cls.data = json.loads(source.read_text(encoding="utf-8"))

    def test_unknown_frame_is_filled_after_reset_and_another_stream(self):
        items = self.data["stream_events"]
        old, new = [i for i in items if i["stream"] == "red" and i["frame"] == 1]
        self.assertEqual((old["kind"], new["kind"]), ("unknown", "observed"))
        self.assertTrue(any(i["stream"] == "blue" for i in items[items.index(old):items.index(new)]))
        self.assertTrue(any(i["kind"] == "reset" for i in items[items.index(old):items.index(new)]))

    def test_near_zero_and_long_gap_present_without_full_trajectory_capacity(self):
        pole = self.data["models"]["X"]["groups"][0]["poles"][1]
        self.assertLess(abs(complex(*pole)), 1e-6)
        self.assertTrue(any(i.get("dt") == 4096 for i in self.data["stream_events"]))
        load = self.data["load"]
        count = load["frames"] * load["streams"] * load["states"]
        self.assertGreater(count * np.dtype("complex128").itemsize, load["workspace_bytes"])

    def test_compatible_width_does_not_imply_model_identity(self):
        first, second = self.data["models"].values()
        self.assertEqual(len(first["groups"][0]["poles"]), len(second["groups"][0]["poles"]))
        self.assertNotEqual(first["groups"][0]["poles"], second["groups"][0]["poles"])

    def test_real_pole_uses_real_drive_and_readout(self):
        groups = {item["id"]: item for item in self.data["models"]["X"]["groups"]}
        for event in self.data["stream_events"]:
            if event["kind"] != "observed":
                continue
            poles = groups[event["group"]]["poles"]
            for index, pole in enumerate(poles):
                if pole[1] == 0:
                    self.assertEqual(event["drive"][index][1], 0)
                    self.assertEqual(event["output"][index][1], 0)
