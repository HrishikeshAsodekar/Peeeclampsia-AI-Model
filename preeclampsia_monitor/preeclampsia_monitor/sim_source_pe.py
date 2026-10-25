"""
sim_source_pe.py
================
DEMO (no hardware) source for the preeclampsia monitor.

It re-uses the SAME multi-sensor generator as the vascular project
(sim_source.SimGenerator) and therefore produces the SAME serial row format:

    (t_ms, ir, red, gsr_raw12, ax, ay, az, gx, gy, gz)

Only the three "body" scenarios are different - they are mapped onto the
pulse-wave shapes the stiffness DSP already understands:

    normal        healthy pregnancy: vasodilated, elastic waveform, good HRV
                  (resting HR is a little higher than non-pregnant, as in real pregnancy)
    borderline    reflected wave arrives earlier, HRV reduced
    preeclampsia  early + strong reflected wave, low HRV, higher resting HR
                  (the pattern reported in the literature for preeclampsia:
                   raised vascular resistance + sympathetic over-activity)

THIS IS FAKE DATA for development / demos only - not a real patient.
"""

import threading
import time

import sim_source

PE_PROFILES = {
    "normal":       {"hr_bpm": 78, "sdnn_ms": 70, "notch_pos": 0.30, "notch_val": 0.55,
                     "dic_pos": 0.45, "dic_val": 0.62, "foot_pos": 0.75},
    "borderline":   {"hr_bpm": 84, "sdnn_ms": 45, "notch_pos": 0.22, "notch_val": 0.45,
                     "dic_pos": 0.40, "dic_val": 0.70, "foot_pos": 0.68},
    "preeclampsia": {"hr_bpm": 90, "sdnn_ms": 22, "notch_pos": 0.14, "notch_val": 0.35,
                     "dic_pos": 0.28, "dic_val": 0.82, "foot_pos": 0.55},
}

SCENARIO_LABELS = {
    "normal": "Normal pregnancy",
    "borderline": "Borderline",
    "preeclampsia": "Preeclampsia-like",
}


class PESimGenerator(sim_source.SimGenerator):
    """SimGenerator with pregnancy scenarios. scenario=None -> random."""

    def __init__(self, scenario=None, stress=None, motion=True, fs=100.0, seed=None):
        # build the parent with a valid stock profile, then swap in the pregnancy one
        super().__init__(profile="moderate", stress=stress, motion=motion, fs=fs, seed=seed)
        if scenario is None:
            scenario = self.rng.choice(list(PE_PROFILES))
        self.scenario = scenario
        self.profile_name = scenario
        self.cfg = dict(PE_PROFILES[scenario])
        if self.stress:
            self.cfg["hr_bpm"] += 12
        self.base_period = 60000.0 / self.cfg["hr_bpm"]
        self.period = self.base_period


class PEDemoSource(threading.Thread):
    """Drop-in replacement for sensor_hub.DemoSource using the pregnancy scenarios."""

    def __init__(self, hub, scenario=None, stress=None, fs=100.0):
        super().__init__(daemon=True)
        self.hub, self.fs = hub, fs
        self.gen = PESimGenerator(scenario=scenario, stress=stress, fs=fs)
        self._stop_evt = threading.Event()

    @property
    def scenario(self):
        return self.gen.scenario

    def run(self):
        self.hub.simulated = {"ppg", "gsr", "mpu"}
        self.hub.post(f"DEMO source running (scenario '{SCENARIO_LABELS[self.gen.scenario]}', "
                      f"{'stressed' if self.gen.stress else 'calm'}) - synthetic data")
        t0, n = time.perf_counter(), 0
        while not self._stop_evt.is_set():
            due = int((time.perf_counter() - t0) * self.fs)
            while n < due:
                self.hub.push(self.gen.next_sample())
                n += 1
            time.sleep(0.005)

    def stop(self):
        self._stop_evt.set()
