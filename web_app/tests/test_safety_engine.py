"""
test_safety_engine.py
=====================
Automated verification tests for clinical safety rules and priority escalation.
"""

import unittest
from web_app.safety_engine import evaluate_clinical_safety, classify_blood_pressure

class TestClinicalSafetyEngine(unittest.TestCase):

    def test_severe_blood_pressure_triggers_critical_alert(self):
        """BP >= 160/110 must trigger emergency escalation."""
        res_sys = classify_blood_pressure(162, 95)
        self.assertEqual(res_sys["category"], "SEVERE_HYPERTENSION")
        self.assertTrue(res_sys["is_emergency"])

        res_dia = classify_blood_pressure(145, 112)
        self.assertEqual(res_dia["category"], "SEVERE_HYPERTENSION")
        self.assertTrue(res_dia["is_emergency"])

        # In full evaluation
        profile = {"weeks": 34, "bp": {"sys": 165, "dia": 105, "ts": 10000000000}, "symptoms": []}
        safety = evaluate_clinical_safety(profile, {"connected": True, "finger": True, "motion_level": "Still", "clean_beats": 10})
        self.assertEqual(safety["escalation_tier"], "CRITICAL")
        self.assertEqual(safety["status"], "EMERGENCY_ALERT")

    def test_hypertensive_blood_pressure_triggers_alert(self):
        """BP >= 140/90 must trigger clinical alert."""
        res = classify_blood_pressure(142, 92)
        self.assertEqual(res["category"], "HYPERTENSION")
        self.assertFalse(res["is_emergency"])

        profile = {"weeks": 32, "bp": {"sys": 142, "dia": 92, "ts": 10000000000}, "symptoms": []}
        safety = evaluate_clinical_safety(profile, {"connected": True, "finger": True, "motion_level": "Still", "clean_beats": 8})
        self.assertEqual(safety["escalation_tier"], "RED")
        self.assertEqual(safety["status"], "CLINICAL_ALERT")

    def test_red_flag_symptoms_override_low_ai_score(self):
        """Red-flag urgent symptoms must escalate even if AI predicts low risk."""
        profile = {"weeks": 36, "bp": {"sys": 118, "dia": 76, "ts": 10000000000}, "symptoms": ["severe_headache", "vision"]}
        ai_low = {"predicted_risk": "low risk", "high_risk_pct": 5.0}
        
        safety = evaluate_clinical_safety(
            profile,
            {"connected": True, "finger": True, "motion_level": "Still", "clean_beats": 10, "psi": 15},
            ai_risk_assessment=ai_low
        )
        self.assertEqual(safety["escalation_tier"], "RED")
        self.assertEqual(safety["status"], "CLINICAL_ALERT")
        self.assertTrue(safety["ai_overridden"])
        self.assertTrue(any("Severe or persistent headache" in a for a in safety["alerts"]))

    def test_poor_quality_signal_shows_unable_to_assess(self):
        """Motion or missing finger must NEVER output Low Risk."""
        # 1. No finger
        profile = {"weeks": 30, "bp": None, "symptoms": []}
        safety_no_finger = evaluate_clinical_safety(
            profile,
            {"connected": True, "finger": False, "motion_level": "Still", "clean_beats": 0}
        )
        self.assertEqual(safety_no_finger["status"], "UNABLE_TO_ASSESS")
        self.assertEqual(safety_no_finger["sensor_verdict"], "NO_FINGER")

        # 2. Heavy motion
        safety_motion = evaluate_clinical_safety(
            profile,
            {"connected": True, "finger": True, "motion_level": "Heavy", "acc_rms": 0.18, "clean_beats": 0}
        )
        self.assertEqual(safety_motion["status"], "UNABLE_TO_ASSESS")
        self.assertEqual(safety_motion["sensor_verdict"], "MOTION_GATED")

    def test_gestational_age_under_20_weeks(self):
        """Early pregnancy (< 20 weeks) flagged as baseline."""
        profile = {"weeks": 16, "bp": {"sys": 116, "dia": 74, "ts": 10000000000}, "symptoms": []}
        safety = evaluate_clinical_safety(
            profile,
            {"connected": True, "finger": True, "motion_level": "Still", "clean_beats": 10, "psi": 12}
        )
        self.assertTrue(any("clinically defined after 20 weeks" in r for r in safety["reasons"]))

if __name__ == "__main__":
    unittest.main()

