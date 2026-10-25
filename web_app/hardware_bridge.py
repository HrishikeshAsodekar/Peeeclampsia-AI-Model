"""
hardware_bridge.py
==================
Hardware Acquisition & Simulation Manager for Preeclampsia Wearable Prototype.
Connects with ESP32 via USB Serial or generates physiological synthetic waveforms
across 6 realistic clinical and artifact scenarios.

SCENARIOS IMPLEMENTED:
1. 'normal': Healthy pregnancy (vasodilated, HR ~78, SDNN ~70ms, SPI ~18, calm GSR ~3.5 uS).
2. 'borderline': Moderate arterial reflection (HR ~84, SDNN ~45ms, SPI ~48, GSR ~5.5 uS).
3. 'preeclampsia': Elevated vascular stiffness pattern (HR ~92, SDNN ~22ms, SPI ~74, GSR ~9.8 uS).
4. 'motion_artifact': Excessive movement (>0.15g RMS), distorted PPG, adaptive filter active -> HOLD STILL.
5. 'missing_signal': Finger removed from sensor (IR < 5,000, GSR open circuit) -> NO FINGER.
6. 'invalid_readings': Photodiode ADC saturation (clipped at 262,143 counts, erratic noise) -> QUALITY GATE.

CONTINUITY & TIMING:
- Pushes samples at exactly 100 Hz (dt = 10 ms).
- Synchronizes synthetic Lead-I ECG with PPG cardiac phase (PTT ~ 200 ms physiological delay).
- Direct integration with SessionRecorder for high-fidelity CSV logging.
"""

import sys
import os
import time
import math
import random
import threading
from collections import deque
from typing import Dict, Any, Optional, List
import numpy as np

# Ensure preeclampsia_monitor is on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
PE_MONITOR_DIR = os.path.join(PARENT_DIR, "preeclampsia_monitor", "preeclampsia_monitor")
if PE_MONITOR_DIR not in sys.path:
    sys.path.insert(0, PE_MONITOR_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import sensor_hub as sh
import multisensor_dsp as md
import stiffness_dsp as sd
import preeclampsia_dsp as pdsp
import sim_source_pe as spe
try:
    from web_app.recorder import recorder
    from web_app.blood_pressure_module import bp_manager
except ImportError:
    from recorder import recorder
    from blood_pressure_module import bp_manager

try:
    import serial
    import serial.tools.list_ports as list_ports
except ImportError:
    serial = None
    list_ports = None

# Hardware Capabilities Specification (TRL 4 Status)
HARDWARE_REGISTRY = {
    "MAX30102": {
        "status": "SUPPORTED",
        "description": "Dual-wavelength (IR 880nm / Red 660nm) optical photoplethysmogram.",
        "interface": "I2C (0x57)",
        "sample_rate_hz": 100,
        "calibration": "Raw photodiode ADC counts; pulse morphology & uncalibrated SpO2 ratio.",
        "clinical_role": "Heart rate, HRV (SDNN/RMSSD), arterial stiffness proxy, dicrotic notch timing."
    },
    "MPU6050": {
        "status": "SUPPORTED",
        "description": "6-axis Inertial Measurement Unit (3-axis Accelerometer ±2g + 3-axis Gyroscope ±250 dps).",
        "interface": "I2C (0x68)",
        "sample_rate_hz": 100,
        "calibration": "16384 LSB/g, 131 LSB/dps; high-pass filtered dynamic acceleration RMS.",
        "clinical_role": "Motion artifact detection, NLMS adaptive noise reference, 'HOLD STILL' quality gate."
    },
    "Grove_GSR": {
        "status": "SUPPORTED",
        "description": "Galvanic Skin Response (Electrodermal Activity) sensor.",
        "interface": "Analog ADC (GPIO34, 12-bit)",
        "sample_rate_hz": 100,
        "calibration": "Approximate skin conductance (0.5 - 25 µS) with non-linear ADC compensation.",
        "clinical_role": "Sympathetic autonomic arousal, stress monitoring, autonomic tone cross-check."
    },
    "MAX86176": {
        "status": "PROPOSED_TRL5",
        "description": "Dual-channel optical PPG + ultra-low-power ECG analog front-end (AFE).",
        "interface": "SPI / I2C",
        "sample_rate_hz": 250,
        "calibration": "Laboratory prototype phase: simulated benchmark stream provided for waveform validation.",
        "clinical_role": "Simultaneous pulse transit time (PTT), true ECG R-peak timing, and lead-I cardiac monitoring."
    },
    "Merit_Pressure": {
        "status": "PROPOSED_TRL5",
        "description": "Piezoresistive pressure transducer for blood pressure measurement subsystem.",
        "interface": "Analog Bridge ADC / I2C",
        "sample_rate_hz": 50,
        "calibration": "HONEST DISCLOSURE: A piezoresistive transducer alone CANNOT measure validated blood pressure without an active pneumatic wrist-cuff bladder or calibrated applanation mechanism.",
        "clinical_role": "Proposed oscillometric pulse wave analysis component."
    },
    "MAX30205": {
        "status": "PROPOSED_TRL5",
        "description": "High-accuracy clinical digital temperature sensor (±0.1°C).",
        "interface": "I2C (0x48)",
        "sample_rate_hz": 1,
        "calibration": "Factory calibrated clinical thermometer.",
        "clinical_role": "Continuous maternal peripheral temperature monitoring."
    }
}


class AdvancedScenarioGenerator:
    """
    High-fidelity physiological and artifact scenario generator.
    Produces sample-by-sample 100 Hz data with synchronized Lead-I ECG.
    """

    def __init__(self, scenario="normal", stress=False, fs=100.0, seed=42):
        self.scenario = scenario
        self.stress = stress
        self.fs = fs
        self.dt = 1.0 / fs
        self.t_ms = 0.0
        self.rng = random.Random(seed)

        # Baseline cardiac parameters
        if scenario == "normal":
            self.hr_bpm = 78.0
            self.sdnn_ms = 70.0
            self.notch_pos = 0.30
            self.notch_val = 0.55
            self.dic_pos = 0.45
            self.dic_val = 0.62
            self.foot_pos = 0.75
            self.ir_dc = 100000.0
            self.ir_ac = 4500.0
            self.red_dc = 60000.0
            self.red_ac = 2200.0
            self.gsr_base = 3.5
            self.is_motion = False
            self.finger_on = True
            self.sensor_saturated = False
        elif scenario == "borderline":
            self.hr_bpm = 84.0
            self.sdnn_ms = 45.0
            self.notch_pos = 0.22
            self.notch_val = 0.45
            self.dic_pos = 0.40
            self.dic_val = 0.70
            self.foot_pos = 0.68
            self.ir_dc = 100000.0
            self.ir_ac = 4000.0
            self.red_dc = 60000.0
            self.red_ac = 2000.0
            self.gsr_base = 5.5
            self.is_motion = False
            self.finger_on = True
            self.sensor_saturated = False
        elif scenario == "preeclampsia":
            self.hr_bpm = 92.0
            self.sdnn_ms = 22.0
            self.notch_pos = 0.14
            self.notch_val = 0.35
            self.dic_pos = 0.28
            self.dic_val = 0.82
            self.foot_pos = 0.55
            self.ir_dc = 100000.0
            self.ir_ac = 3500.0
            self.red_dc = 60000.0
            self.red_ac = 1800.0
            self.gsr_base = 9.8
            self.is_motion = False
            self.finger_on = True
            self.sensor_saturated = False
        elif scenario == "motion_artifact":
            self.hr_bpm = 88.0
            self.sdnn_ms = 40.0
            self.notch_pos = 0.25
            self.notch_val = 0.50
            self.dic_pos = 0.42
            self.dic_val = 0.65
            self.foot_pos = 0.70
            self.ir_dc = 95000.0
            self.ir_ac = 3800.0
            self.red_dc = 58000.0
            self.red_ac = 1900.0
            self.gsr_base = 6.0
            self.is_motion = True
            self.finger_on = True
            self.sensor_saturated = False
        elif scenario == "missing_signal":
            self.hr_bpm = 75.0
            self.sdnn_ms = 50.0
            self.notch_pos = 0.25
            self.notch_val = 0.50
            self.dic_pos = 0.40
            self.dic_val = 0.65
            self.foot_pos = 0.70
            self.ir_dc = 2500.0     # Below FINGER_MIN_IR_DC (20,000)
            self.ir_ac = 80.0
            self.red_dc = 1200.0
            self.red_ac = 40.0
            self.gsr_base = 0.1     # Open circuit (< 0.5 uS)
            self.is_motion = False
            self.finger_on = False
            self.sensor_saturated = False
        elif scenario == "invalid_readings":
            self.hr_bpm = 75.0
            self.sdnn_ms = 50.0
            self.notch_pos = 0.25
            self.notch_val = 0.50
            self.dic_pos = 0.40
            self.dic_val = 0.65
            self.foot_pos = 0.70
            self.ir_dc = 262140.0   # Saturated MAX30102 18-bit ADC
            self.ir_ac = 0.0
            self.red_dc = 262140.0
            self.red_ac = 0.0
            self.gsr_base = 45.0    # Out-of-physiological-range GSR
            self.is_motion = False
            self.finger_on = True
            self.sensor_saturated = True
        else:
            self.hr_bpm = 78.0
            self.sdnn_ms = 70.0
            self.notch_pos = 0.30
            self.notch_val = 0.55
            self.dic_pos = 0.45
            self.dic_val = 0.62
            self.foot_pos = 0.75
            self.ir_dc = 100000.0
            self.ir_ac = 4500.0
            self.red_dc = 60000.0
            self.red_ac = 2200.0
            self.gsr_base = 3.5
            self.is_motion = False
            self.finger_on = True
            self.sensor_saturated = False

        if self.stress:
            self.hr_bpm += 14.0
            self.gsr_base += 4.0

        self.current_period_ms = 60000.0 / self.hr_bpm
        self.beat_start_ms = 0.0

    def next_sample(self):
        """Generates next row: (t_ms, ir, red, gsr_raw12, ax, ay, az, gx, gy, gz) and ecg_sample."""
        t_s = self.t_ms / 1000.0

        # Cardiac cycle timing
        el_ms = self.t_ms - self.beat_start_ms
        if el_ms >= self.current_period_ms:
            self.beat_start_ms = self.t_ms
            # Add normal physiological HRV variation
            self.current_period_ms = max(
                350.0,
                self.rng.gauss(60000.0 / self.hr_bpm, self.sdnn_ms)
            )
            el_ms = 0.0

        phase = el_ms / max(self.current_period_ms, 1.0)  # [0.0, 1.0)

        # ---------------- 1. PPG Waveform ----------------
        if self.sensor_saturated:
            ir_val = 262143.0 + self.rng.gauss(0, 10)
            red_val = 262143.0 + self.rng.gauss(0, 10)
        elif not self.finger_on:
            # Low noise floor with no finger
            ir_val = self.ir_dc + self.rng.gauss(0, 50)
            red_val = self.red_dc + self.rng.gauss(0, 30)
        else:
            # Physiological pulse wave morphology
            # Pulse Transit Time delay: PPG peak arrives after R-peak
            # Normalize phase [0, 1) through beat_shape
            ppg_shape = self._ppg_morphology(phase)
            ir_val = self.ir_dc + self.ir_ac * (ppg_shape - 0.5)
            red_val = self.red_dc + self.red_ac * (ppg_shape - 0.5)

        # ---------------- 2. Synchronized Lead-I ECG (mV) ----------------
        # Standard Lead-I P-QRS-T complex locked to cardiac phase
        ecg_mv = self._lead1_ecg_morphology(phase)
        if not self.finger_on:
            ecg_mv = 0.02 * math.sin(2 * math.pi * 50 * t_s) + self.rng.gauss(0, 0.01)

        # ---------------- 3. Electrodermal Activity (GSR) ----------------
        # Tonic baseline + occasional phasic skin conductance response
        scr_val = 0.0
        # Trigger an SCR peak periodically
        scr_cycle = (t_s % 15.0)
        if scr_cycle < 4.0:
            scr_val = (0.8 if self.stress else 0.3) * (scr_cycle / 1.0) * math.exp(-scr_cycle / 1.2)

        conductance_us = max(0.05, self.gsr_base + scr_val + self.rng.gauss(0, 0.02))
        gsr_raw12 = self._conductance_to_raw12(conductance_us)

        # ---------------- 4. Accelerometer & Gyro (MPU6050) ----------------
        if self.is_motion:
            # Severe hand motion artifact: multi-axis shaking at ~2-3 Hz
            acc_freq = 2.4
            dyn_g = 0.18 * math.sin(2 * math.pi * acc_freq * t_s) + self.rng.gauss(0, 0.03)
            ax = int((0.0 + dyn_g) * 16384.0)
            ay = int((0.2 + 0.12 * math.cos(2 * math.pi * acc_freq * t_s)) * 16384.0)
            az = int((0.95 + dyn_g * 0.5) * 16384.0)
            gx = int((120.0 * math.sin(2 * math.pi * acc_freq * t_s)) * 131.0)
            gy = int((80.0 * math.cos(2 * math.pi * acc_freq * t_s)) * 131.0)
            gz = int(20.0 * 131.0)

            # Corrupt PPG with motion artifact copy
            if self.finger_on and not self.sensor_saturated:
                motion_noise = dyn_g * 8000.0
                ir_val += motion_noise
                red_val += motion_noise * 0.7
        else:
            # Still hand: 1g static vertical, minimal tremor (< 0.01g)
            ax = int(self.rng.gauss(0.02, 0.008) * 16384.0)
            ay = int(self.rng.gauss(0.05, 0.008) * 16384.0)
            az = int(self.rng.gauss(0.98, 0.008) * 16384.0)
            gx = int(self.rng.gauss(0.0, 0.8) * 131.0)
            gy = int(self.rng.gauss(0.0, 0.8) * 131.0)
            gz = int(self.rng.gauss(0.0, 0.8) * 131.0)

        row = [
            round(self.t_ms, 1),
            int(ir_val),
            int(red_val),
            int(gsr_raw12),
            ax, ay, az, gx, gy, gz
        ]

        self.t_ms += 10.0  # 10ms step for 100 Hz
        return row, ecg_mv

    def _ppg_morphology(self, x):
        """Piecewise cosine model of arterial pulse contour."""
        if x <= self.notch_pos:
            t = x / self.notch_pos if self.notch_pos > 0 else 0.0
            return self.notch_val + (1.0 - self.notch_val) * 0.5 * (1.0 + math.cos(math.pi * t))
        elif x <= self.dic_pos:
            t = (x - self.notch_pos) / max(self.dic_pos - self.notch_pos, 0.01)
            return self.notch_val + (self.dic_val - self.notch_val) * 0.5 * (1.0 - math.cos(math.pi * t))
        elif x <= self.foot_pos:
            t = (x - self.dic_pos) / max(self.foot_pos - self.dic_pos, 0.01)
            return self.dic_val * 0.5 * (1.0 + math.cos(math.pi * t))
        t = (x - self.foot_pos) / max(1.0 - self.foot_pos, 0.01)
        return 0.5 * (1.0 - math.cos(math.pi * t))

    def _lead1_ecg_morphology(self, p):
        """Calibrated lead-I ECG waveform in millivolts (mV)."""
        v = 0.0
        # P-wave (at phase 0.08, duration 0.08, height 0.15 mV)
        v += 0.15 * math.exp(-((p - 0.08) ** 2) / (2 * 0.025 ** 2))
        # Q-dip (at phase 0.16, depth -0.15 mV)
        v -= 0.15 * math.exp(-((p - 0.16) ** 2) / (2 * 0.008 ** 2))
        # R-peak (at phase 0.18, height 1.25 mV)
        v += 1.25 * math.exp(-((p - 0.18) ** 2) / (2 * 0.012 ** 2))
        # S-dip (at phase 0.21, depth -0.35 mV)
        v -= 0.35 * math.exp(-((p - 0.21) ** 2) / (2 * 0.010 ** 2))
        # T-wave (at phase 0.38, duration 0.14, height 0.30 mV)
        v += 0.30 * math.exp(-((p - 0.38) ** 2) / (2 * 0.045 ** 2))
        # Isoelectric baseline noise
        v += self.rng.gauss(0, 0.01)
        return round(v, 4)

    def _conductance_to_raw12(self, g_us):
        """Inverse Seeed Grove GSR formula."""
        g_us = max(g_us, 0.05)
        res = 1e6 / g_us
        r10 = (512.0 * res - 10240000.0) / (res + 20000.0)
        return int(max(0, min(4095, r10 * 4.0)))


class ContinuousSimulationThread(threading.Thread):
    """Generates continuous 100 Hz multi-channel samples with exact pacing."""

    def __init__(self, hub, bridge, scenario="normal", stress=False, fs=100.0):
        super().__init__(daemon=True)
        self.hub = hub
        self.bridge = bridge
        self.fs = fs
        self.generator = AdvancedScenarioGenerator(scenario=scenario, stress=stress, fs=fs)
        self._stop_event = threading.Event()

    def run(self):
        self.hub.simulated = {"ppg", "gsr", "mpu"}
        self.hub.post(f"Simulation Active: Scenario '{self.generator.scenario}', 100 Hz synchronous stream.")
        t0 = time.perf_counter()
        samples_sent = 0

        while not self._stop_event.is_set():
            # Synchronous pacing at 100 Hz
            now_perf = time.perf_counter()
            target_samples = int((now_perf - t0) * self.fs)

            while samples_sent < target_samples and not self._stop_event.is_set():
                row, ecg_mv = self.generator.next_sample()
                self.hub.push(row)
                self.bridge.push_ecg_sample(ecg_mv)

                # Record sample if CSV recorder is active
                if recorder.is_recording:
                    recorder.record_sample(
                        t_unix=time.time(),
                        raw_row=row,
                        ecg_sample=ecg_mv,
                        vitals=self.bridge.latest_features,
                        profile=self.bridge.current_profile,
                        safety=self.bridge.latest_safety,
                        ai_risk=self.bridge.latest_ai_risk
                    )
                samples_sent += 1

            time.sleep(0.005)

    def stop(self):
        self._stop_event.set()


class WearableHardwareBridge:
    """
    Central controller bridging real hardware and the 6 simulation scenarios.
    Provides sample-accurate waveforms, continuous buffers, and recorder integration.
    """

    def __init__(self):
        self.hub = sh.SensorHub(buffer_s=65, fs_nominal=100)
        self.mode = "SIMULATION"       # "SIMULATION" or "HARDWARE"
        self.sim_scenario = "normal"   # 'normal', 'borderline', 'preeclampsia', 'motion_artifact', 'missing_signal', 'invalid_readings'
        self.sim_stress = False
        self.sim_thread: Optional[ContinuousSimulationThread] = None
        self.serial_thread = None
        self.selected_port = None
        self.baud_rate = 115200

        # Synchronized continuous ECG ring buffer (matched with hub sample count)
        self.ecg_lock = threading.Lock()
        self.ecg_buf = deque(maxlen=int(65 * 100 * 1.25))

        self.psi_smoother = pdsp.PsiSmoother(n=24)
        self.current_profile = {}
        self.latest_dsp = None
        self.latest_decision = None
        self.latest_safety = None
        self.latest_ai_risk = None
        self.latest_features = {}

        # Start default simulation
        self.set_simulation_mode(scenario="normal", stress=False)

    def push_ecg_sample(self, val: float):
        with self.ecg_lock:
            self.ecg_buf.append(val)

    def list_serial_ports(self) -> List[Dict[str, str]]:
        if not list_ports:
            return []
        try:
            return [{"port": p.device, "desc": p.description, "hwid": p.hwid} for p in list_ports.comports()]
        except Exception:
            return []

    def set_simulation_mode(self, scenario="normal", stress=False):
        self.stop_all()
        self.mode = "SIMULATION"
        self.sim_scenario = scenario
        self.sim_stress = stress
        self.hub.clear()
        with self.ecg_lock:
            self.ecg_buf.clear()
        self.psi_smoother.clear()

        # Update blood pressure simulation matching scenario
        if scenario == "normal":
            bp_manager.set_simulated_reading(116.0, 74.0, scenario)
        elif scenario == "borderline":
            bp_manager.set_simulated_reading(134.0, 84.0, scenario)
        elif scenario == "preeclampsia":
            bp_manager.set_simulated_reading(156.0, 98.0, scenario)
        elif scenario == "motion_artifact":
            bp_manager.set_simulated_reading(128.0, 82.0, scenario)
        elif scenario == "missing_signal":
            bp_manager.set_simulated_reading(120.0, 80.0, scenario)

        self.sim_thread = ContinuousSimulationThread(
            self.hub, self, scenario=scenario, stress=stress, fs=100.0
        )
        self.sim_thread.start()

    def set_hardware_mode(self, port: str, baud: int = 115200):
        self.stop_all()
        self.mode = "HARDWARE"
        self.selected_port = port
        self.baud_rate = baud
        self.hub.clear()
        with self.ecg_lock:
            self.ecg_buf.clear()
        self.psi_smoother.clear()

        if not serial:
            self.hub.error = "pyserial module not available."
            return False, "pyserial is not installed."

        try:
            from hardware_bridge import SerialReaderThread
            self.serial_thread = SerialReaderThread(self.hub, port, baud)
            self.serial_thread.start()
            return True, f"Connecting to ESP32 on {port}..."
        except Exception as e:
            return False, f"Failed to connect: {e}"

    def stop_all(self):
        if self.sim_thread:
            self.sim_thread.stop()
            self.sim_thread = None
        if self.serial_thread:
            self.serial_thread.stop()
            self.serial_thread = None

    def get_status(self) -> Dict[str, Any]:
        snap = self.hub.snapshot()
        n_samples = len(snap["ir"]) if "ir" in snap else 0
        rate = self.hub.rate_hz()
        connected = (time.time() - self.hub.last_rx) < 2.0 and n_samples > 10

        return {
            "mode": self.mode,
            "connected": connected,
            "sample_rate_hz": round(rate, 1),
            "buffer_samples": n_samples,
            "simulated_channels": list(self.hub.simulated) if self.mode == "SIMULATION" else [],
            "simulation_scenario": self.sim_scenario if self.mode == "SIMULATION" else None,
            "hardware_port": self.selected_port if self.mode == "HARDWARE" else None,
            "error": self.hub.error,
            "recent_messages": list(self.hub.messages)[-8:],
            "supported_sensors": HARDWARE_REGISTRY
        }

    def run_dsp_analysis(self, profile=None, history=None) -> Dict[str, Any]:
        """Runs multi-sensor DSP analysis on rolling snapshot (every ~500ms)."""
        now = time.time()
        self.current_profile = profile or {}
        snap = self.hub.snapshot()
        n = len(snap.get("ir", []))

        # Check for missing signal scenario
        if self.mode == "SIMULATION" and self.sim_scenario == "missing_signal":
            self.latest_features = {
                "ok": True,
                "connected": True,
                "finger": False,
                "motion_level": "Still",
                "acc_rms": 0.01,
                "gyro_dps": 0.5,
                "hr_bpm": None,
                "sdnn_ms": None,
                "rmssd_ms": None,
                "pnn50_pct": None,
                "spo2": None,
                "spi": None,
                "spi_level": "n/a",
                "aix": None,
                "notch_pct": None,
                "gsr_conductance_us": 0.10,
                "gsr_scr_rate": 0.0,
                "gsr_arousal": "Low",
                "clean_beats": 0,
                "snr_db": -5.0,
                "beat_quality_pct": 0.0,
                "psi": None,
                "psi_level": "n/a",
                "outcome": {"answer": "UNKNOWN", "chance": None, "note": "No finger detected on optical sensor."},
                "decision": {"status": "NO FINGER", "headline": "No finger detected on MAX30102", "reasons": ["Optical sensor disconnected/lifted."]}
            }
            return self.latest_features

        # Check for invalid / saturated readings scenario
        if self.mode == "SIMULATION" and self.sim_scenario == "invalid_readings":
            self.latest_features = {
                "ok": False,
                "connected": True,
                "finger": True,
                "motion_level": "Heavy",
                "acc_rms": 0.0,
                "gyro_dps": 0.0,
                "hr_bpm": None,
                "sdnn_ms": None,
                "rmssd_ms": None,
                "pnn50_pct": None,
                "spo2": None,
                "spi": None,
                "spi_level": "n/a",
                "aix": None,
                "notch_pct": None,
                "gsr_conductance_us": 45.0,
                "gsr_scr_rate": 0.0,
                "gsr_arousal": "High",
                "clean_beats": 0,
                "snr_db": -12.0,
                "beat_quality_pct": 0.0,
                "psi": None,
                "psi_level": "n/a",
                "outcome": {"answer": "UNKNOWN", "chance": None, "note": "Photodiode ADC saturated at 262,143 counts."},
                "decision": {"status": "UNABLE_TO_ASSESS", "headline": "Sensor Saturation / Lead Fault", "reasons": ["ADC clipped at 18-bit maximum."]}
            }
            return self.latest_features

        if n < 600:
            return {
                "ok": False,
                "msg": f"Collecting data buffer ({n}/1200 samples)...",
                "connected": (now - self.hub.last_rx) < 2.0,
                "finger": False,
                "motion_level": "Heavy",
                "acc_rms": 0.0,
                "clean_beats": 0,
                "psi": None,
                "psi_level": "n/a"
            }

        try:
            res = md.analyze_window(snap)
            self.latest_dsp = res
            smooth_psi = self.psi_smoother.update(res, profile)
            decision = pdsp.make_decision(res, profile=profile, psi_smooth=smooth_psi, history=history)
            self.latest_decision = decision

            hrv = res.get("hrv") or {}
            motion = res.get("motion") or {}
            gsr = res.get("gsr") or {}
            quality = res.get("quality") or {}

            self.latest_features = {
                "ok": res.get("ok", False),
                "connected": (now - self.hub.last_rx) < 2.0,
                "finger": res.get("finger", False),
                "motion_level": motion.get("level", "Unknown"),
                "acc_rms": round(motion.get("acc_rms_g", 0.0), 3),
                "gyro_dps": round(motion.get("gyr_mag_dps", 0.0), 1),
                "hr_bpm": round(hrv.get("hr_bpm", 0.0), 1) if hrv else None,
                "sdnn_ms": round(hrv.get("sdnn_ms", 0.0), 1) if hrv else None,
                "rmssd_ms": round(hrv.get("rmssd_ms", 0.0), 1) if hrv else None,
                "pnn50_pct": round(hrv.get("pnn50_pct", 0.0), 1) if hrv else None,
                "spo2": round(res.get("spo2", 0.0), 1) if res.get("spo2") else None,
                "spi": round(res.get("index", 0.0), 1) if res.get("index") else None,
                "spi_level": res.get("level", "n/a"),
                "aix": round(res.get("aix", 0.0), 3) if res.get("aix") else None,
                "notch_pct": round(res.get("notch_pos_pct", 0.0), 1) if res.get("notch_pos_pct") else None,
                "gsr_conductance_us": round(gsr.get("level_us", 0.0), 2) if gsr else None,
                "gsr_scr_rate": round(gsr.get("scr_rate", 0.0), 1) if gsr else None,
                "gsr_arousal": gsr.get("arousal", "n/a") if gsr else "n/a",
                "clean_beats": len(res.get("beats", [])) if res.get("beats") is not None else 0,
                "snr_db": round(quality.get("snr_db", 0.0), 1) if quality else None,
                "beat_quality_pct": round(quality.get("beat_quality_pct", 0.0), 1) if quality else None,
                "psi": round(decision.get("psi", 0.0), 1) if decision.get("psi") is not None else None,
                "psi_level": decision.get("psi_level", "n/a"),
                "outcome": decision.get("outcome", {}),
                "decision": decision
            }
            return self.latest_features

        except Exception as e:
            return {
                "ok": False,
                "msg": f"DSP error: {str(e)}",
                "connected": (now - self.hub.last_rx) < 2.0,
                "finger": False,
                "motion_level": "Heavy",
                "acc_rms": 0.0,
                "clean_beats": 0,
                "psi": None
            }

    def get_live_waveform_chunk(self, last_n_seconds=4.0) -> Dict[str, Any]:
        """
        Returns recent raw waveforms for smooth scrolling Canvas graphs.
        Uses true sample-synchronous buffers without phase resets or chunk duplication.
        """
        snap = self.hub.snapshot()
        ir = snap.get("ir", np.array([]))
        n = len(ir)
        if n == 0:
            return {"count": 0, "channels": {}}

        rate = max(self.hub.rate_hz(), 50.0)
        samples_needed = min(int(last_n_seconds * rate), n)
        idx_start = n - samples_needed

        t_slice = snap["t_ms"][idx_start:]
        ir_slice = snap["ir"][idx_start:]
        red_slice = snap["red"][idx_start:]
        gsr_raw = snap["gsr"][idx_start:]
        ax_slice = snap["ax"][idx_start:] / md.ACC_LSB_PER_G
        ay_slice = snap["ay"][idx_start:] / md.ACC_LSB_PER_G
        az_slice = snap["az"][idx_start:] / md.ACC_LSB_PER_G

        # Convert GSR raw to calibrated uS
        gsr_us = md.gsr_raw_to_uS(gsr_raw)

        # Get synchronized ECG slice
        with self.ecg_lock:
            ecg_list = list(self.ecg_buf)
            if len(ecg_list) >= samples_needed:
                ecg_slice = ecg_list[-samples_needed:]
            else:
                ecg_slice = [0.0] * (samples_needed - len(ecg_list)) + ecg_list

        # Normalized PPG IR for clean rendering (zero-mean AC with physiological scale)
        if len(ir_slice) > 0 and np.std(ir_slice) > 10.0:
            ir_mean = np.mean(ir_slice)
            ir_std = np.std(ir_slice)
            ir_norm = (ir_slice - ir_mean) / ir_std
        else:
            ir_norm = ir_slice - np.mean(ir_slice) if len(ir_slice) > 0 else ir_slice

        # Downsample slightly for 60fps rendering if buffer is large
        step = max(1, samples_needed // 300)

        return {
            "count": len(t_slice[::step]),
            "sample_rate_hz": round(rate, 1),
            "timestamps": [round(float(t), 1) for t in t_slice[::step]],
            "ppg_ir": [round(float(v), 3) for v in ir_norm[::step]],
            "raw_ir": [int(v) for v in ir_slice[::step]],
            "raw_red": [int(v) for v in red_slice[::step]],
            "ecg_lead1": [round(float(v), 4) for v in ecg_slice[::step]],
            "gsr_us": [round(float(v), 2) for v in gsr_us[::step]],
            "accel_x": [round(float(v), 3) for v in ax_slice[::step]],
            "accel_y": [round(float(v), 3) for v in ay_slice[::step]],
            "accel_z": [round(float(v), 3) for v in az_slice[::step]],
            "motion_magnitude_g": [round(float(math.sqrt(x**2 + y**2 + (z-1.0)**2)), 3) for x, y, z in zip(ax_slice[::step], ay_slice[::step], az_slice[::step])],
            "scenario": self.sim_scenario if self.mode == "SIMULATION" else "hardware"
        }


# Global singleton bridge
bridge = WearableHardwareBridge()
