"""
test_ml_pipeline.py
===================
Automated verification tests for the maternal clinical ML risk models and audit.
"""

import unittest
import os
import json
from web_app.ml_pipeline import ClinicalRiskPredictor, load_data, METRICS_PATH

class TestMLPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = ClinicalRiskPredictor()

    def test_dataset_loading(self):
        """Dataset must load with 1,014 records and 6 clinical features."""
        X, y, df = load_data()
        self.assertEqual(len(X), 1014)
        self.assertEqual(list(X.columns), ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"])
        self.assertIn("high risk", y.unique())

    def test_model_metrics_validity(self):
        """Model metrics file must contain sensitivity, specificity, and Brier score."""
        self.assertTrue(os.path.exists(METRICS_PATH))
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
        rf = metrics["standard_full_cohort_evaluations"]["RandomForest"]
        self.assertGreater(rf["sensitivity_high_risk"], 0.70)
        self.assertGreater(rf["specificity_high_risk"], 0.85)
        self.assertLess(rf["brier_score_high_risk"], 0.15)
        # Check deduplicated audit metrics
        dedup = metrics["deduplicated_holdout_evaluation"]
        self.assertGreater(dedup["specificity"], 0.90)

    def test_prediction_with_full_features(self):
        """Prediction with hypertensive parameters must produce high risk."""
        res = self.predictor.predict(
            age=36,
            systolic_bp=155,
            diastolic_bp=100,
            heart_rate=95,
            blood_glucose=12.0,
            body_temp=98.6
        )
        self.assertTrue(res["assessable"])
        self.assertGreater(res["high_risk_prob"], 0.50)
        self.assertEqual(res["uncertainty_level"], "Low")
        self.assertEqual(len(res["missing_variables"]), 0)

    def test_prediction_with_missing_variables(self):
        """Missing blood glucose and temp must impute with median and flag uncertainty."""
        res = self.predictor.predict(
            age=28,
            systolic_bp=115,
            diastolic_bp=75,
            heart_rate=72
        )
        self.assertTrue(res["assessable"])
        self.assertIn("BS", res["missing_variables"])
        self.assertIn("BodyTemp", res["missing_variables"])
        self.assertEqual(res["uncertainty_level"], "Moderate")

    def test_prediction_unassessable_when_no_vitals(self):
        """If neither BP nor HR is provided, model must refuse to predict."""
        res = self.predictor.predict(age=25)
        self.assertFalse(res["assessable"])
        self.assertEqual(res["predicted_risk"], "Unable to assess")

if __name__ == "__main__":
    unittest.main()
