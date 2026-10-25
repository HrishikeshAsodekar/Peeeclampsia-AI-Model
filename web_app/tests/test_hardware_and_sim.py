"""
test_hardware_and_sim.py
========================
Automated verification tests for simulation streaming and hardware abstraction.
"""

import unittest
import time
from web_app.hardware_bridge import WearableHardwareBridge, HARDWARE_REGISTRY

class TestHardwareAndSim(unittest.TestCase):

    def setUp(self):
        self.bridge = WearableHardwareBridge()

    def tearDown(self):
        self.bridge.stop_all()

    def test_simulation_stream_generation(self):
        """Simulation mode must generate 100 Hz samples across all channels."""
        self.bridge.set_simulation_mode(scenario="normal", stress=False)
        time.sleep(1.0)
        status = self.bridge.get_status()
        self.assertEqual(status["mode"], "SIMULATION")
        self.assertTrue(status["connected"])
        self.assertGreater(status["buffer_samples"], 50)
        self.assertEqual(status["sample_rate_hz"], 100.0)

    def test_waveform_chunk_retrieval(self):
        """Chunk retrieval must return valid PPG, ECG, GSR, and MPU channels."""
        self.bridge.set_simulation_mode(scenario="borderline", stress=True)
        time.sleep(1.0)
        chunk = self.bridge.get_live_waveform_chunk(last_n_seconds=2.0)
        self.assertIn("ppg_ir", chunk)
        self.assertIn("ecg_lead1", chunk)
        self.assertIn("gsr_us", chunk)
        self.assertIn("accel_x", chunk)
        self.assertGreater(chunk["count"], 10)

    def test_missing_signal_scenario(self):
        """Missing signal scenario must trigger no-finger state and gate vitals."""
        self.bridge.set_simulation_mode(scenario="missing_signal")
        time.sleep(0.5)
        vitals = self.bridge.run_dsp_analysis()
        self.assertFalse(vitals["finger"])
        self.assertIsNone(vitals["hr_bpm"])
        self.assertEqual(vitals["decision"]["status"], "NO FINGER")

    def test_motion_artifact_scenario(self):
        """Motion artifact scenario must trigger heavy motion."""
        self.bridge.set_simulation_mode(scenario="motion_artifact")
        time.sleep(1.5)
        chunk = self.bridge.get_live_waveform_chunk(last_n_seconds=1.0)
        self.assertGreater(max(chunk["motion_magnitude_g"]), 0.10)

    def test_invalid_readings_scenario(self):
        """Invalid readings scenario must trigger quality gate alert."""
        self.bridge.set_simulation_mode(scenario="invalid_readings")
        time.sleep(0.5)
        vitals = self.bridge.run_dsp_analysis()
        self.assertEqual(vitals["decision"]["status"], "UNABLE_TO_ASSESS")

    def test_hardware_registry_integrity(self):
        """Hardware registry must contain supported and proposed TRL 5 entries."""
        self.assertIn("MAX30102", HARDWARE_REGISTRY)
        self.assertEqual(HARDWARE_REGISTRY["MAX30102"]["status"], "SUPPORTED")
        self.assertIn("Merit_Pressure", HARDWARE_REGISTRY)
        self.assertEqual(HARDWARE_REGISTRY["Merit_Pressure"]["status"], "PROPOSED_TRL5")
        self.assertIn("CANNOT measure validated blood pressure", HARDWARE_REGISTRY["Merit_Pressure"]["calibration"])

if __name__ == "__main__":
    unittest.main()
