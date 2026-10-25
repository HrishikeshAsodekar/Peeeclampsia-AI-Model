"""
test_recorder.py
================
Automated verification tests for the high-precision CSV session recorder.
"""

import unittest
import os
import time
import pandas as pd
from web_app.recorder import SessionRecorder, CSV_HEADER, RECORDINGS_DIR

class TestSessionRecorder(unittest.TestCase):

    def setUp(self):
        self.rec = SessionRecorder()

    def tearDown(self):
        if self.rec.is_recording:
            self.rec.stop_recording()

    def test_csv_header_completeness(self):
        """CSV header must contain all 46 multi-sensor and clinical parameters."""
        self.assertEqual(len(CSV_HEADER), 46)
        self.assertIn("timestamp_iso", CSV_HEADER)
        self.assertIn("raw_ir", CSV_HEADER)
        self.assertIn("raw_red", CSV_HEADER)
        self.assertIn("synthetic_ecg_mv", CSV_HEADER)
        self.assertIn("gsr_conductance_us", CSV_HEADER)
        self.assertIn("accel_x_g", CSV_HEADER)
        self.assertIn("cuff_bp_systolic_mmhg", CSV_HEADER)
        self.assertIn("safety_status", CSV_HEADER)
        self.assertIn("ai_predicted_risk", CSV_HEADER)

    def test_start_and_stop_recording(self):
        """Recorder must start, write valid rows, and stop cleanly."""
        start_res = self.rec.start_recording(source_mode="SIMULATION", scenario_or_port="normal")
        self.assertTrue(start_res["ok"])
        self.assertTrue(self.rec.is_recording)
        filepath = start_res["file_path"]

        # Record sample rows
        for i in range(20):
            raw_row = [i * 10.0, 100000 + i * 10, 60000, 1800, 500, 200, 16000, 0, 0, 0]
            self.rec.record_sample(
                t_unix=time.time(),
                raw_row=raw_row,
                ecg_sample=1.2,
                vitals={"hr_bpm": 78.0, "sdnn_ms": 65.0, "psi": 22.0},
                profile={"bp": {"sys": 120.0, "dia": 78.0, "ts": time.time()}},
                safety={"status": "GOOD", "escalation_tier": "GREEN", "headline": "Reassuring"},
                ai_risk={"predicted_risk": "low risk", "high_risk_pct": 12.0}
            )

        status = self.rec.get_status()
        self.assertEqual(status["row_count"], 20)
        self.assertGreaterEqual(len(status["preview_rows"]), 2)

        stop_res = self.rec.stop_recording()
        self.assertTrue(stop_res["ok"])
        self.assertFalse(self.rec.is_recording)
        self.assertEqual(stop_res["total_samples"], 20)

        # Inspect written CSV file
        self.assertTrue(os.path.exists(filepath))
        df = pd.read_csv(filepath)
        self.assertEqual(len(df), 20)
        self.assertEqual(df["source_mode"].iloc[0], "SIMULATION")
        self.assertEqual(df["heart_rate_bpm"].iloc[0], 78.0)
        self.assertEqual(df["cuff_bp_systolic_mmhg"].iloc[0], 120.0)

        # Clean test file
        if os.path.exists(filepath):
            os.remove(filepath)

    def test_missing_values_preservation(self):
        """Missing parameters must be recorded as empty/NaN, NEVER silently zeroed."""
        start_res = self.rec.start_recording(source_mode="SIMULATION", scenario_or_port="missing_signal")
        filepath = start_res["file_path"]

        # Push row with no cuff BP and no vitals
        raw_row = [10.0, 2000, 1000, 100, 0, 0, 16384, 0, 0, 0]
        self.rec.record_sample(
            t_unix=time.time(),
            raw_row=raw_row,
            ecg_sample=0.0,
            vitals=None,
            profile=None,
            safety=None,
            ai_risk=None
        )
        self.rec.stop_recording()

        df = pd.read_csv(filepath, keep_default_na=True)
        # Check that BP systolic is NaN, not 0.0
        self.assertTrue(pd.isna(df["cuff_bp_systolic_mmhg"].iloc[0]))
        self.assertTrue(pd.isna(df["heart_rate_bpm"].iloc[0]))

        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == "__main__":
    unittest.main()

