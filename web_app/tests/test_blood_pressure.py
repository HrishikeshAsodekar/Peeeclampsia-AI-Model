"""
test_blood_pressure.py
======================
Automated verification tests for the modular blood pressure subsystem.
"""

import unittest
from web_app.blood_pressure_module import BloodPressureManager

class TestBloodPressureModule(unittest.TestCase):

    def setUp(self):
        self.bpm = BloodPressureManager()

    def test_manual_cuff_classification(self):
        """Manual cuff reading must be classified under ACOG guidelines."""
        # Normal
        norm = self.bpm.set_manual_cuff_reading(118, 76)
        self.assertEqual(norm["classification"], "Normal")
        self.assertFalse(norm["is_estimate"])
        self.assertFalse(norm["is_simulated"])

        # Gestational Hypertension (>=140/90)
        htn = self.bpm.set_manual_cuff_reading(144, 92)
        self.assertEqual(htn["classification"], "Gestational Hypertension")

        # Severe Hypertension (>=160/110)
        sev = self.bpm.set_manual_cuff_reading(168, 112)
        self.assertEqual(sev["classification"], "Severe Hypertension")

    def test_wrist_ptt_estimation_model(self):
        """PTT model must return reasonable estimates and disclose error margin."""
        res = self.bpm.estimate_wrist_ptt_bp(ptt_ms=220.0)
        self.assertTrue(res["is_estimate"])
        self.assertIn("systolic_mmhg", res)
        self.assertIn("diastolic_mmhg", res)
        self.assertGreater(res["systolic_mmhg"], 90.0)
        self.assertLess(res["systolic_mmhg"], 180.0)
        self.assertEqual(res["standard_error_mmhg"], 8.5)
        self.assertIn("CANNOT replace upper-arm cuff", res["regulatory_note"])

    def test_ptt_calibration(self):
        """Calibrating PTT against reference cuff must update model status."""
        self.bpm.calibrate_ptt(ptt_ms=210.0, reference_sys=125.0, reference_dia=80.0)
        self.assertTrue(self.bpm.calibration_curve["is_calibrated"])
        self.assertEqual(self.bpm.calibration_curve["reference_cuff_sys"], 125.0)

    def test_simulated_bp_labeling(self):
        """Simulated readings must be explicitly labeled as simulation."""
        sim = self.bpm.set_simulated_reading(152, 96, "preeclampsia")
        self.assertTrue(sim["is_simulated"])
        self.assertEqual(sim["method"], "SIMULATED_HEMODYNAMIC")
        self.assertIn("SYNTHETIC BENCHMARK", sim["regulatory_note"])

if __name__ == "__main__":
    unittest.main()

