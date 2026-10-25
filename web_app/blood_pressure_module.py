"""
blood_pressure_module.py
========================
Modular Blood Pressure Architecture for Preeclampsia Wearable Prototype.
Prepares the platform for future wrist-worn blood pressure instrumentation
while strictly enforcing medical safety, clinical governance, and honest labeling.

CHANNELS & METHOD CLASSIFICATIONS:
1. VALIDATED_MANUAL_CUFF:
   - Gold standard upper-arm oscillometric / auscultatory cuff measurement.
   - Entered manually by user or clinician.
   - Status: FULLY IMPLEMENTED & ACTIVE.
2. VALIDATED_BLUETOOTH_CUFF:
   - External Bluetooth Low Energy (BLE) arm cuff (e.g. Omron / Welch Allyn GATT service).
   - Status: ARCHITECTURE READY (BLE GATT profile defined).
3. ESTIMATED_WRIST_PTT (Planned TRL 5):
   - Pulse Transit Time (PTT) derived from simultaneous ECG R-peak (MAX86176) to
     optical PPG peak (MAX30102).
   - Status: RESEARCH PROTOTYPE ESTIMATOR (Requires individual cuff calibration).
   - Label: 'ESTIMATE (PTT-derived, unvalidated)'.
4. ESTIMATED_PULSE_MORPHOLOGY (Experimental):
   - Waveform morphology features (Stiffness Index, Rise Time, Augmentation Index).
   - Status: EXPLORATORY PROXY (Cannot substitute for blood pressure measurement).
5. SIMULATED_HEMODYNAMIC:
   - Synthetic blood pressure values linked to demonstration scenarios.
   - Label: 'SIMULATED'.
"""

import time
from typing import Dict, Any, Optional

class BloodPressureManager:
    """Manages blood pressure data sources, validation, estimation, and provenance."""

    def __init__(self):
        self.current_reading: Optional[Dict[str, Any]] = None
        self.calibration_curve = {
            "a_sys": -45.0,  # BP = a * ln(PTT) + b
            "b_sys": 380.0,
            "a_dia": -30.0,
            "b_dia": 240.0,
            "is_calibrated": False,
            "calibration_timestamp": None,
            "reference_cuff_sys": None,
            "reference_cuff_dia": None
        }

    def set_manual_cuff_reading(self, systolic: float, diastolic: float, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """Records a validated upper-arm cuff measurement."""
        ts = timestamp or time.time()
        self.current_reading = {
            "systolic_mmhg": float(systolic),
            "diastolic_mmhg": float(diastolic),
            "timestamp": ts,
            "method": "VALIDATED_MANUAL_CUFF",
            "is_estimate": False,
            "is_simulated": False,
            "confidence_pct": 98.0,
            "device_label": "Upper-arm Sphygmomanometer (User-entered)",
            "classification": self.classify_bp(systolic, diastolic),
            "regulatory_note": "Clinically validated reference measurement method."
        }
        return self.current_reading

    def set_simulated_reading(self, systolic: float, diastolic: float, scenario_name: str = "normal") -> Dict[str, Any]:
        """Sets simulated blood pressure matching demonstration profile."""
        self.current_reading = {
            "systolic_mmhg": float(systolic),
            "diastolic_mmhg": float(diastolic),
            "timestamp": time.time(),
            "method": "SIMULATED_HEMODYNAMIC",
            "is_estimate": True,
            "is_simulated": True,
            "confidence_pct": 50.0,
            "scenario": scenario_name,
            "device_label": f"Simulation Profile ({scenario_name.title()})",
            "classification": self.classify_bp(systolic, diastolic),
            "regulatory_note": "SYNTHETIC BENCHMARK: Demonstrates UI escalation logic only."
        }
        return self.current_reading

    def estimate_wrist_ptt_bp(self, ptt_ms: float) -> Dict[str, Any]:
        """
        Exploratory Pulse Transit Time (PTT) blood pressure estimation.
        Moens-Korteweg / Bramwell-Hill relationship:
        BP ~ a * ln(PTT) + b
        """
        if ptt_ms <= 0 or ptt_ms > 500:
            return {
                "ok": False,
                "msg": "Unphysiological PTT interval",
                "systolic_mmhg": None,
                "diastolic_mmhg": None,
                "is_estimate": True
            }

        # Apply logarithmic PTT transfer model
        import math
        sys_est = self.calibration_curve["a_sys"] * math.log(ptt_ms) + self.calibration_curve["b_sys"]
        dia_est = self.calibration_curve["a_dia"] * math.log(ptt_ms) + self.calibration_curve["b_dia"]
        
        sys_est = max(80.0, min(200.0, sys_est))
        dia_est = max(50.0, min(130.0, dia_est))

        est_result = {
            "systolic_mmhg": round(sys_est, 1),
            "diastolic_mmhg": round(dia_est, 1),
            "timestamp": time.time(),
            "method": "ESTIMATED_WRIST_PTT",
            "is_estimate": True,
            "is_simulated": False,
            "ptt_ms": round(ptt_ms, 1),
            "is_calibrated": self.calibration_curve["is_calibrated"],
            "confidence_pct": 65.0 if self.calibration_curve["is_calibrated"] else 25.0,
            "device_label": "MAX86176 ECG-PPG Pulse Transit Time Estimator",
            "classification": self.classify_bp(sys_est, dia_est),
            "standard_error_mmhg": 8.5,
            "regulatory_note": (
                "ESTIMATE ONLY: Wrist optical/PTT methods are subject to vasomotor tone shifts, "
                "sensor contact pressure, and hydrostatic offsets. CANNOT replace upper-arm cuff."
            )
        }
        return est_result

    def calibrate_ptt(self, ptt_ms: float, reference_sys: float, reference_dia: float):
        """Calibrates PTT model against a concurrent reference arm cuff."""
        import math
        if ptt_ms > 0:
            # Adjust offset b
            self.calibration_curve["b_sys"] = reference_sys - (self.calibration_curve["a_sys"] * math.log(ptt_ms))
            self.calibration_curve["b_dia"] = reference_dia - (self.calibration_curve["a_dia"] * math.log(ptt_ms))
            self.calibration_curve["is_calibrated"] = True
            self.calibration_curve["calibration_timestamp"] = time.time()
            self.calibration_curve["reference_cuff_sys"] = reference_sys
            self.calibration_curve["reference_cuff_dia"] = reference_dia

    @staticmethod
    def classify_bp(sys: float, dia: float) -> str:
        if sys >= 160 or dia >= 110:
            return "Severe Hypertension"
        if sys >= 140 or dia >= 90:
            return "Gestational Hypertension"
        if sys >= 130 or dia >= 80:
            return "Borderline"
        return "Normal"

    def get_current_reading(self) -> Optional[Dict[str, Any]]:
        return self.current_reading


# Global singleton instance
bp_manager = BloodPressureManager()

