"""
sim_source.py
=============
Synthetic multi-sensor stream generator (PPG + GSR + MPU6050) used by the
laptop app's "DEMO (no hardware)" source and for offline testing of the DSP.
It mirrors the simulation built into esp32_multisensor.py, so both give the
same kind of data.

Each call to SimGenerator.next_sample() returns one row in the SAME format
the ESP32 sends over serial:

    (t_ms, ir, red, gsr_raw12, ax, ay, az, gx, gy, gz)

  ir/red      : MAX30102-style 18-bit counts
  gsr_raw12   : 12-bit ADC counts (what the ESP32 reads from the Grove GSR)
  ax..az      : MPU6050 raw accel counts (+/-2 g range -> 16384 LSB/g)
  gx..gz      : MPU6050 raw gyro counts  (+/-250 dps  -> 131 LSB/dps)

Motion bursts are injected on purpose: during a burst the accelerometer
moves AND a scaled, slightly delayed copy of that motion is added to the
PPG. That is exactly the situation the adaptive noise canceller is built
to fix, so the "before vs after" graph has something real to show.

THIS IS FAKE DATA for development/demos only.
"""

import math
import random

PROFILES = {
    "elastic":  {"hr_bpm": 70, "sdnn_ms": 80, "notch_pos": 0.30, "notch_val": 0.55,
                 "dic_pos": 0.45, "dic_val": 0.62, "foot_pos": 0.75},
    "moderate": {"hr_bpm": 75, "sdnn_ms": 50, "notch_pos": 0.22, "notch_val": 0.45,
                 "dic_pos": 0.40, "dic_val": 0.70, "foot_pos": 0.68},
    "stiff":    {"hr_bpm": 80, "sdnn_ms": 20, "notch_pos": 0.14, "notch_val": 0.35,
                 "dic_pos": 0.28, "dic_val": 0.82, "foot_pos": 0.55},
}


def beat_shape(x, notch_pos, notch_val, dic_pos, dic_val, foot_pos):
    """One cardiac cycle, x in [0,1): systolic peak -> notch -> reflected wave -> foot."""
    if x <= notch_pos:
        t = x / notch_pos if notch_pos > 0 else 0.0
        return notch_val + (1.0 - notch_val) * 0.5 * (1.0 + math.cos(math.pi * t))
    elif x <= dic_pos:
        t = (x - notch_pos) / (dic_pos - notch_pos)
        return notch_val + (dic_val - notch_val) * 0.5 * (1.0 - math.cos(math.pi * t))
    elif x <= foot_pos:
        t = (x - dic_pos) / (foot_pos - dic_pos)
        return dic_val * 0.5 * (1.0 + math.cos(math.pi * t))
    t = (x - foot_pos) / (1.0 - foot_pos)
    return 0.5 * (1.0 - math.cos(math.pi * t))


def conductance_to_raw12(g_us):
    """Inverse of the Seeed Grove GSR formula (used only to make fake ADC counts)."""
    g_us = max(g_us, 0.05)
    res = 1e6 / g_us
    r10 = (512.0 * res - 10240000.0) / (res + 20000.0)
    return int(max(0, min(4095, r10 * 4.0)))


class SimGenerator:
    def __init__(self, profile=None, stress=None, motion=True, fs=100.0, seed=None):
        self.rng = random.Random(seed)
        self.profile_name = profile or self.rng.choice(list(PROFILES))
        self.cfg = dict(PROFILES[self.profile_name])
        self.stress = self.rng.random() < 0.5 if stress is None else stress
        if self.stress:
            self.cfg["hr_bpm"] += 12
        self.motion_enabled = motion
        self.fs = fs
        self.dt_ms = 1000.0 / fs
        self.t = 0.0
        self.base_period = 60000.0 / self.cfg["hr_bpm"]
        self.period = self.base_period
        self.beat_start = 0.0
        # GSR model
        self.tonic0 = 7.0 if self.stress else 3.5
        self.scr_rate_per_s = (9.0 if self.stress else 2.0) / 60.0
        self.scr_events = []  # (t_start_s, amplitude_uS)
        # motion model
        self.next_burst = 12.0 + self.rng.random() * 8.0
        self.burst_end = -1.0
        self.burst_amp = 0.0
        self.burst_freq = 2.0
        self.burst_phase = [0.0, 1.0, 2.0]
        self.delay_buf = [(0.0, 0.0, 0.0)] * 3

    def _gauss(self, mu, sigma):
        return self.rng.gauss(mu, sigma)

    def next_sample(self):
        t_s = self.t / 1000.0

        # ---- cardiac cycle ----
        el = self.t - self.beat_start
        if el >= self.period:
            self.beat_start = self.t
            self.period = max(300.0, self._gauss(self.base_period, self.cfg["sdnn_ms"]))
            el = 0.0
        shape = beat_shape(el / self.period, self.cfg["notch_pos"], self.cfg["notch_val"],
                           self.cfg["dic_pos"], self.cfg["dic_val"], self.cfg["foot_pos"])
        breath = 900.0 * math.sin(2 * math.pi * 0.22 * t_s)

        # ---- motion bursts ----
        if self.motion_enabled and t_s >= self.next_burst and self.burst_end < t_s:
            dur = 3.0 + self.rng.random() * 2.5
            self.burst_end = t_s + dur
            self.burst_amp = 0.05 + self.rng.random() * 0.13
            self.burst_freq = 1.3 + self.rng.random() * 1.5
            self.burst_phase = [self.rng.random() * 6.28 for _ in range(3)]
            self.next_burst = self.burst_end + 15.0 + self.rng.random() * 20.0
        moving = self.motion_enabled and t_s < self.burst_end
        if moving:
            env = min(1.0, (self.burst_end - t_s) / 0.5, 1.0) if (self.burst_end - t_s) < 0.5 else 1.0
            w = 2 * math.pi * self.burst_freq * t_s
            dax = self.burst_amp * env * math.sin(w + self.burst_phase[0])
            day = 0.6 * self.burst_amp * env * math.sin(w + self.burst_phase[1])
            daz = 0.9 * self.burst_amp * env * math.sin(w + self.burst_phase[2])
        else:
            dax = day = daz = 0.0

        ax = 0.03 + dax + self._gauss(0, 0.004)
        ay = -0.02 + day + self._gauss(0, 0.004)
        az = 1.0 + daz + self._gauss(0, 0.004)
        gscale = 60.0 if moving else 0.0
        gx = gscale * (dax / max(self.burst_amp, 1e-6) if moving else 0) + self._gauss(0, 0.4)
        gy = gscale * (day / max(self.burst_amp, 1e-6) if moving else 0) + self._gauss(0, 0.4)
        gz = self._gauss(0, 0.4)

        # PPG artifact = linear, delayed copy of the motion (what the LMS canceller can remove)
        self.delay_buf.append((dax, day, daz))
        d_dax, d_day, d_daz = self.delay_buf.pop(0)
        artifact = 8000.0 * (0.8 * d_dax + 0.4 * d_day + 1.0 * d_daz)

        ir = 100000 + breath + 3000.0 * shape + artifact + self._gauss(0, 150)
        red = 60000 + breath * 0.6 + 1000.0 * shape + artifact * 0.35 + self._gauss(0, 90)

        # ---- GSR ----
        if self.rng.random() < self.scr_rate_per_s / self.fs:
            self.scr_events.append((t_s, 0.25 + self.rng.random() * 0.45))
        self.scr_events = [e for e in self.scr_events if t_s - e[0] < 25.0]
        g = self.tonic0 + 0.3 * math.sin(2 * math.pi * t_s / 90.0)
        for (t0, amp) in self.scr_events:
            dt = t_s - t0
            g += amp * 1.6 * (math.exp(-dt / 4.0) - math.exp(-dt / 0.8))
        g += self._gauss(0, 0.01)
        gsr_raw = conductance_to_raw12(g)

        row = (int(self.t), int(ir), int(red), gsr_raw,
               int(ax * 16384), int(ay * 16384), int(az * 16384),
               int(gx * 131), int(gy * 131), int(gz * 131))
        self.t += self.dt_ms
        return row
