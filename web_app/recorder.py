"""
recorder.py
===========
High-Precision Multi-Parameter Session Recorder for TRL 4 Maternal Monitoring.
Records complete, time-synchronized raw sensor streams and derived clinical
metrics for both hardware and simulation sessions.

PRESERVES DATA INTEGRITY:
- High-resolution millisecond timestamps (ISO 8601 UTC & Epoch float).
- Distinguishes raw samples (100 Hz) from windowed derived features (~2 Hz).
- Missing values are explicitly formatted as empty fields or NaN (never silently zeroed).
- Thread-safe disk spooling + in-memory live preview buffer.
- Exports comprehensive CSV compatible with scientific analysis (Pandas, R, MATLAB).
"""

import os
import csv
import time
import threading
from datetime import datetime, timezone
from collections import deque
from typing import Dict, Any, Optional, List

RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), "data", "recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)

CSV_HEADER = [
    "timestamp_iso",
    "timestamp_unix",
    "elapsed_s",
    "session_id",
    "sample_id",
    "source_mode",
    "scenario_or_port",
    # Raw Sensor Channels
    "raw_ir",
    "raw_red",
    "raw_gsr_adc",
    "gsr_conductance_us",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "synthetic_ecg_mv",
    # Derived Hemodynamic Vitals
    "heart_rate_bpm",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50_pct",
    "spo2_pct",
    "stiffness_spi",
    "aix",
    "dicrotic_notch_pct",
    # Electrodermal / Autonomic
    "gsr_tonic_us",
    "gsr_scr_rate",
    "gsr_arousal",
    # Movement & Signal Quality
    "motion_rms_g",
    "motion_level",
    "adaptive_filter_active",
    "snr_db",
    "beat_quality_pct",
    "finger_detected",
    # Blood Pressure (Validated or Estimated)
    "cuff_bp_systolic_mmhg",
    "cuff_bp_diastolic_mmhg",
    "cuff_bp_source",
    "cuff_bp_age_hours",
    # Clinical Safety & Risk Assessment
    "safety_status",
    "safety_escalation_tier",
    "safety_headline",
    "ai_predicted_risk",
    "ai_high_risk_prob_pct",
    "ai_uncertainty_level",
    "ai_model_version"
]


class SessionRecorder:
    """Thread-safe manager for recording all streaming and derived parameters."""

    def __init__(self):
        self.lock = threading.Lock()
        self.is_recording = False
        self.session_id: Optional[str] = None
        self.start_time: float = 0.0
        self.source_mode: str = "SIMULATION"
        self.scenario_or_port: str = "normal"
        self.sample_counter: int = 0
        self.current_file_path: Optional[str] = None
        self._file_handle = None
        self._csv_writer = None
        # In-memory preview buffer (last 50 rows)
        self.preview_buffer: deque = deque(maxlen=50)

    def start_recording(self, source_mode: str = "SIMULATION", scenario_or_port: str = "normal") -> Dict[str, Any]:
        """Initiates a new recording session."""
        with self.lock:
            if self.is_recording:
                return {"ok": False, "msg": "Recording already in progress", "session_id": self.session_id}

            now = time.time()
            dt_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.session_id = f"REC_{dt_str}"
            self.start_time = now
            self.source_mode = source_mode
            self.scenario_or_port = scenario_or_port
            self.sample_counter = 0
            self.preview_buffer.clear()

            filename = f"maternal_session_{self.session_id}.csv"
            self.current_file_path = os.path.join(RECORDINGS_DIR, filename)

            try:
                self._file_handle = open(self.current_file_path, "w", newline="", encoding="utf-8")
                self._csv_writer = csv.writer(self._file_handle)
                self._csv_writer.writerow(CSV_HEADER)
                self._file_handle.flush()
                self.is_recording = True
                return {
                    "ok": True,
                    "session_id": self.session_id,
                    "file_path": self.current_file_path,
                    "filename": filename
                }
            except Exception as e:
                return {"ok": False, "msg": f"Failed to create file: {e}"}

    def stop_recording(self) -> Dict[str, Any]:
        """Stops the current recording session and closes file."""
        with self.lock:
            if not self.is_recording:
                return {"ok": False, "msg": "No active recording to stop"}

            self.is_recording = False
            total_samples = self.sample_counter
            total_duration = round(time.time() - self.start_time, 2)
            filepath = self.current_file_path

            if self._file_handle:
                try:
                    self._file_handle.flush()
                    self._file_handle.close()
                except Exception:
                    pass
                self._file_handle = None
                self._csv_writer = None

            return {
                "ok": True,
                "session_id": self.session_id,
                "total_samples": total_samples,
                "duration_seconds": total_duration,
                "file_path": filepath,
                "filename": os.path.basename(filepath) if filepath else None
            }

    def record_sample(
        self,
        t_unix: float,
        raw_row: List[float],
        ecg_sample: float,
        vitals: Optional[Dict[str, Any]] = None,
        profile: Optional[Dict[str, Any]] = None,
        safety: Optional[Dict[str, Any]] = None,
        ai_risk: Optional[Dict[str, Any]] = None
    ):
        """Records a single 100 Hz sample with joined clinical context."""
        if not self.is_recording:
            return

        with self.lock:
            if not self._csv_writer:
                return

            self.sample_counter += 1
            now = t_unix
            elapsed = round(now - self.start_time, 4)
            iso_str = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

            # Parse raw channels: (t_ms, ir, red, gsr, ax, ay, az, gx, gy, gz)
            raw_ir = raw_row[1] if len(raw_row) > 1 else ""
            raw_red = raw_row[2] if len(raw_row) > 2 else ""
            raw_gsr = raw_row[3] if len(raw_row) > 3 else ""
            raw_ax = round(raw_row[4] / 16384.0, 4) if len(raw_row) > 4 else ""
            raw_ay = round(raw_row[5] / 16384.0, 4) if len(raw_row) > 5 else ""
            raw_az = round(raw_row[6] / 16384.0, 4) if len(raw_row) > 6 else ""
            raw_gx = round(raw_row[7] / 131.0, 2) if len(raw_row) > 7 else ""
            raw_gy = round(raw_row[8] / 131.0, 2) if len(raw_row) > 8 else ""
            raw_gz = round(raw_row[9] / 131.0, 2) if len(raw_row) > 9 else ""

            # Calibrated GSR
            gsr_us = ""
            if raw_gsr != "":
                try:
                    # Seeed Grove GSR formula
                    r10 = min(float(raw_gsr) / 4.0, 505.0)
                    res_ohm = (1024.0 + 2.0 * r10) * 10000.0 / max(512.0 - r10, 0.1)
                    gsr_us = round(1e6 / res_ohm, 2)
                except Exception:
                    gsr_us = ""

            # Vitals context
            v = vitals or {}
            p = profile or {}
            s = safety or {}
            ai = ai_risk or {}

            # Blood pressure context
            bp = p.get("bp") or {}
            bp_sys = bp.get("sys", "")
            bp_dia = bp.get("dia", "")
            bp_source = "MANUAL_ARM_CUFF" if bp_sys != "" else ""
            bp_age = round((now - bp.get("ts", now)) / 3600.0, 1) if bp_sys != "" else ""

            row = [
                iso_str,
                round(now, 4),
                elapsed,
                self.session_id,
                self.sample_counter,
                self.source_mode,
                self.scenario_or_port,
                raw_ir,
                raw_red,
                raw_gsr,
                gsr_us,
                raw_ax,
                raw_ay,
                raw_az,
                raw_gx,
                raw_gy,
                raw_gz,
                round(ecg_sample, 4),
                v.get("hr_bpm", ""),
                v.get("sdnn_ms", ""),
                v.get("rmssd_ms", ""),
                v.get("pnn50_pct", ""),
                v.get("spo2", ""),
                v.get("spi", ""),
                v.get("aix", ""),
                v.get("notch_pct", ""),
                v.get("gsr_conductance_us", ""),
                v.get("gsr_scr_rate", ""),
                v.get("gsr_arousal", ""),
                v.get("acc_rms", ""),
                v.get("motion_level", ""),
                v.get("adaptive_filter_active", ""),
                v.get("snr_db", ""),
                v.get("beat_quality_pct", ""),
                v.get("finger", ""),
                bp_sys,
                bp_dia,
                bp_source,
                bp_age,
                s.get("status", ""),
                s.get("escalation_tier", ""),
                s.get("headline", ""),
                ai.get("predicted_risk", ""),
                ai.get("high_risk_pct", ""),
                ai.get("uncertainty_level", ""),
                "RandomForest_UCI_v2"
            ]

            try:
                self._csv_writer.writerow(row)
                if self.sample_counter % 25 == 0:
                    self._file_handle.flush()
                # Store preview row (subset for clean display)
                if self.sample_counter % 10 == 0:
                    self.preview_buffer.append({
                        "elapsed": f"{elapsed:.1f}s",
                        "ir": raw_ir,
                        "ecg": round(ecg_sample, 3),
                        "gsr": gsr_us,
                        "hr": v.get("hr_bpm", "--"),
                        "bp": f"{bp_sys}/{bp_dia}" if bp_sys != "" else "--",
                        "status": s.get("status", "--")
                    })
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        """Returns current recording state, elapsed time, and row count."""
        with self.lock:
            elapsed = round(time.time() - self.start_time, 1) if self.is_recording else 0.0
            return {
                "is_recording": self.is_recording,
                "session_id": self.session_id,
                "elapsed_seconds": elapsed,
                "elapsed_formatted": time.strftime("%H:%M:%S", time.gmtime(elapsed)),
                "row_count": self.sample_counter,
                "source_mode": self.source_mode,
                "scenario_or_port": self.scenario_or_port,
                "file_path": self.current_file_path,
                "preview_rows": list(self.preview_buffer)
            }

    def list_recorded_sessions(self) -> List[Dict[str, Any]]:
        """Lists available saved CSV files."""
        files = []
        try:
            for f in sorted(os.listdir(RECORDINGS_DIR), reverse=True):
                if f.endswith(".csv"):
                    p = os.path.join(RECORDINGS_DIR, f)
                    stat = os.stat(p)
                    files.append({
                        "filename": f,
                        "file_path": p,
                        "size_bytes": stat.st_size,
                        "size_kb": round(stat.st_size / 1024, 1),
                        "created_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    })
        except Exception:
            pass
        return files


# Global singleton instance
recorder = SessionRecorder()

