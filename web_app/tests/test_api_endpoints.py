"""
test_api_endpoints.py
=====================
Automated integration tests for Flask REST API, CSV recorder, and BP endpoints.
"""

import unittest
import json
from web_app.server import app

class TestWebAPI(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_index_page(self):
        """Index route must return HTTP 200 and include hospital elements."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Maternal Hemodynamic &amp; Preeclampsia Screening", res.data)
        self.assertIn(b"TRL 4 LABORATORY PROTOTYPE", res.data)

    def test_status_endpoint(self):
        """API status must return JSON with mode, recorder state, and sensors."""
        res = self.client.get("/api/status")
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn("mode", data)
        self.assertIn("recorder", data)
        self.assertIn("supported_sensors", data)

    def test_vitals_endpoint(self):
        """API vitals must return vitals, safety evaluation, and ai_risk."""
        res = self.client.get("/api/vitals")
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn("vitals", data)
        self.assertIn("safety", data)
        self.assertIn("ai_risk", data)
        self.assertIn("recorder", data)

    def test_profile_update(self):
        """Updating pregnancy profile must update weeks, BP, and risk factors."""
        payload = {
            "weeks": 35.0,
            "bp": {"sys": 138.0, "dia": 88.0},
            "risk": ["first_pregnancy", "age35"],
            "symptoms": ["swelling"]
        }
        res = self.client.post("/api/profile", json=payload)
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertTrue(data["ok"])
        self.assertEqual(data["profile"]["weeks"], 35.0)
        self.assertEqual(data["profile"]["bp"]["sys"], 138.0)

    def test_symptom_scanner_negation_handling(self):
        """Scanner must detect positive symptoms and disregard negated ones."""
        payload = {"text": "Patient has severe headache and blurred vision, but no upper abdominal pain and not breathless."}
        res = self.client.post("/api/symptoms/scan", json=payload)
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        keys = data["keys"]
        self.assertIn("severe_headache", keys)
        self.assertIn("vision", keys)
        self.assertNotIn("upper_pain", keys)
        self.assertNotIn("breathless", keys)

    def test_recorder_api_lifecycle(self):
        """Tests Start, Status, and Stop recording API flow."""
        start_res = self.client.post("/api/recorder/start", json={})
        self.assertEqual(start_res.status_code, 200)
        start_data = json.loads(start_res.data)
        self.assertTrue(start_data["ok"])

        status_res = self.client.get("/api/recorder/status")
        status_data = json.loads(status_res.data)
        self.assertTrue(status_data["is_recording"])

        stop_res = self.client.post("/api/recorder/stop")
        stop_data = json.loads(stop_res.data)
        self.assertTrue(stop_data["ok"])

    def test_blood_pressure_api(self):
        """Tests manual cuff entry and PTT estimation API."""
        manual_res = self.client.post("/api/bp/manual", json={"systolic": 130, "diastolic": 84})
        self.assertEqual(manual_res.status_code, 200)
        man_data = json.loads(manual_res.data)
        self.assertTrue(man_data["ok"])
        self.assertEqual(man_data["reading"]["classification"], "Borderline")

        ptt_res = self.client.post("/api/bp/estimate_ptt", json={"ptt_ms": 215.0})
        self.assertEqual(ptt_res.status_code, 200)
        ptt_data = json.loads(ptt_res.data)
        self.assertTrue(ptt_data["is_estimate"])

    def test_mode_scenarios(self):
        """API mode switcher must support all 6 clinical scenarios."""
        for sc in ["normal", "borderline", "preeclampsia", "motion_artifact", "missing_signal", "invalid_readings"]:
            res = self.client.post("/api/mode", json={"mode": "SIMULATION", "scenario": sc})
            self.assertEqual(res.status_code, 200)
            data = json.loads(res.data)
            self.assertEqual(data["scenario"], sc)

    def test_printable_report_endpoint(self):
        """Report endpoint must render printable HTML document."""
        res = self.client.get("/report/print")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Clinical Evaluation Report", res.data)

if __name__ == "__main__":
    unittest.main()
