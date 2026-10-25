"""
esp32_preeclampsia.py  -  MicroPython firmware for the ESP32 (run/save with Thonny)
===================================================================================
Reads THREE sensors and streams one CSV line per sample (~100 Hz) over USB:

    millis,ir,red,gsr,ax,ay,az,gx,gy,gz

  MAX30102 (I2C 0x57)  -> ir, red   (18-bit counts)
  Grove GSR (analog)   -> gsr       (12-bit ADC counts, 0-4095)
  MPU6050  (I2C 0x68)  -> ax,ay,az  (raw accel, +/-2 g  => 16384 LSB/g)
                          gx,gy,gz  (raw gyro,  +/-250 dps => 131 LSB/dps)

WIRING (ESP32 DevKit)
  MAX30102 and MPU6050 SHARE the same I2C bus (different addresses):
      SDA -> GPIO21        SCL -> GPIO22        VIN -> 3V3        GND -> GND
  Grove GSR:
      SIG (yellow) -> GPIO34 (input-only ADC pin)     VCC -> 3V3     GND -> GND
  Keep the MPU6050 firmly attached next to the MAX30102 (same finger/hand),
  otherwise it will not "see" the motion that corrupts the PPG.

PREECLAMPSIA PROJECT NOTE
  Wiring, sensors, sample rate and the serial line format are IDENTICAL to the
  vascular-stiffness firmware, so you can keep using that firmware unchanged.
  The only difference in this file: the built-in simulator now offers
  pregnancy scenarios ("normal" / "borderline" / "preeclampsia") instead of
  "elastic" / "moderate" / "stiff". Use whichever file you like with the
  preeclampsia app.

PER-SENSOR SIMULATION SWITCHES
  If a sensor is not working yet, set its SIM_* flag to True. The script then
  generates fake data for just that sensor and tells the laptop app with a
  "#SIM ..." line, so the app shows a "SIMULATED" banner. Real sensors that are
  missing are NEVER silently replaced by fake data - you get an ERROR instead.

SAVE AS main.py on the device (File -> Save as -> MicroPython device), close
Thonny, then run the laptop app. Only one program can own the COM port.
"""

import time
import math
import random
import struct
from machine import Pin, I2C, ADC

# ----------------------------- user settings --------------------------------
SIM_PPG = True     # True -> fake MAX30102 data
SIM_GSR = False     # True -> fake Grove GSR data
SIM_MPU = True     # True -> fake MPU6050 data (with motion bursts)
SIM_PROFILE = None  # None = random each boot, or "normal" / "borderline" / "preeclampsia"
LED_CURRENT = 0x24  # MAX30102 LED current (0x24 ~ 7 mA). Raise (e.g. 0x3F) if the IR level is weak.
GSR_PIN = 34
SAMPLE_PERIOD_MS = 10   # 100 Hz
# -----------------------------------------------------------------------------


# ============================ MAX30102 driver =================================
class MAX30102:
    ADDR = 0x57
    FIFO_WR, FIFO_OVF, FIFO_RD, FIFO_DATA = 0x04, 0x05, 0x06, 0x07
    FIFO_CFG, MODE_CFG, SPO2_CFG = 0x08, 0x09, 0x0A
    LED_RED, LED_IR, PART_ID = 0x0C, 0x0D, 0xFF

    def __init__(self, i2c):
        self.i2c = i2c
        pid = self._r(self.PART_ID, 1)[0]
        if pid != 0x15:
            print("WARNING: unexpected MAX30102 PART_ID 0x%02X (expected 0x15)" % pid)
        self._w(self.MODE_CFG, 0x40)          # reset
        time.sleep_ms(100)
        self._w(self.FIFO_CFG, 0x1F)          # NO averaging -> true 100 samples/s, rollover on
        self._w(self.MODE_CFG, 0x03)          # SpO2 mode (RED + IR)
        self._w(self.SPO2_CFG, 0x27)          # 4096 nA range, 100 sps, 411 us pulse (18-bit)
        self._w(self.LED_RED, LED_CURRENT)
        self._w(self.LED_IR, LED_CURRENT)
        self._w(self.FIFO_WR, 0)
        self._w(self.FIFO_OVF, 0)
        self._w(self.FIFO_RD, 0)

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.ADDR, reg, bytes([val]))

    def _r(self, reg, n):
        return self.i2c.readfrom_mem(self.ADDR, reg, n)

    def available(self):
        wr = self._r(self.FIFO_WR, 1)[0]
        rd = self._r(self.FIFO_RD, 1)[0]
        return (wr - rd) & 0x1F

    def read_samples(self, n):
        """Drain n samples from the FIFO -> list of (ir, red)."""
        n = min(n, 16)
        d = self._r(self.FIFO_DATA, 6 * n)
        out = []
        for i in range(n):
            o = 6 * i
            red = ((d[o] << 16) | (d[o + 1] << 8) | d[o + 2]) & 0x3FFFF
            ir = ((d[o + 3] << 16) | (d[o + 4] << 8) | d[o + 5]) & 0x3FFFF
            out.append((ir, red))
        return out


# ============================ MPU6050 driver ==================================
class MPU6050:
    def __init__(self, i2c, addr=0x68):
        self.i2c, self.addr = i2c, addr
        who = i2c.readfrom_mem(addr, 0x75, 1)[0]
        if who not in (0x68, 0x69, 0x70, 0x71, 0x72):
            print("WARNING: unexpected MPU6050 WHO_AM_I 0x%02X" % who)
        i2c.writeto_mem(addr, 0x6B, b"\x00")   # wake up
        time.sleep_ms(50)
        i2c.writeto_mem(addr, 0x1A, b"\x03")   # digital low-pass ~44 Hz
        i2c.writeto_mem(addr, 0x1B, b"\x00")   # gyro  +/-250 dps
        i2c.writeto_mem(addr, 0x1C, b"\x00")   # accel +/-2 g

    def read(self):
        d = self.i2c.readfrom_mem(self.addr, 0x3B, 14)
        ax, ay, az, _t, gx, gy, gz = struct.unpack(">hhhhhhh", d)
        return ax, ay, az, gx, gy, gz


# ============================ Grove GSR =======================================
class GSR:
    def __init__(self, pin):
        self.adc = ADC(Pin(pin))
        self.adc.atten(ADC.ATTN_11DB)          # 0 - ~3.3 V range

    def read(self):
        s = 0
        for _ in range(8):                      # average 8 reads to tame ADC noise
            s += self.adc.read_u16() >> 4       # -> 0..4095
        return s >> 3


# ============================ simulation (per sensor) =========================
PROFILES = {
    "normal":       {"hr": 78, "sdnn": 70, "np": 0.30, "nv": 0.55, "dp": 0.45, "dv": 0.62, "fp": 0.75},
    "borderline":   {"hr": 84, "sdnn": 45, "np": 0.22, "nv": 0.45, "dp": 0.40, "dv": 0.70, "fp": 0.68},
    "preeclampsia": {"hr": 90, "sdnn": 22, "np": 0.14, "nv": 0.35, "dp": 0.28, "dv": 0.82, "fp": 0.55},
}


def gauss(mu, sigma):
    u1 = max(random.random(), 1e-9)
    u2 = random.random()
    return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2 * math.pi * u2)


def beat_shape(x, c):
    if x <= c["np"]:
        t = x / c["np"]
        return c["nv"] + (1.0 - c["nv"]) * 0.5 * (1.0 + math.cos(math.pi * t))
    if x <= c["dp"]:
        t = (x - c["np"]) / (c["dp"] - c["np"])
        return c["nv"] + (c["dv"] - c["nv"]) * 0.5 * (1.0 - math.cos(math.pi * t))
    if x <= c["fp"]:
        t = (x - c["dp"]) / (c["fp"] - c["dp"])
        return c["dv"] * 0.5 * (1.0 + math.cos(math.pi * t))
    t = (x - c["fp"]) / (1.0 - c["fp"])
    return 0.5 * (1.0 - math.cos(math.pi * t))


def conductance_to_raw12(g_us):
    g_us = max(g_us, 0.05)
    res = 1e6 / g_us
    r10 = (512.0 * res - 10240000.0) / (res + 20000.0)
    return int(max(0, min(4095, r10 * 4.0)))


class Simulator:
    def __init__(self):
        name = SIM_PROFILE or random.choice(list(PROFILES))
        self.name = name
        self.c = dict(PROFILES[name])
        self.stress = random.random() < 0.5
        if self.stress:
            self.c["hr"] += 12
        self.base = 60000.0 / self.c["hr"]
        self.period, self.beat0 = self.base, 0.0
        self.tonic0 = 7.0 if self.stress else 3.5
        self.scr_rate = (9.0 if self.stress else 2.0) / 60.0
        self.scr = []
        self.next_burst = 12.0 + random.random() * 8.0
        self.burst_end = -1.0
        self.amp, self.freq, self.ph = 0.1, 2.0, [0.0, 1.0, 2.0]
        self.dbuf = [(0.0, 0.0, 0.0)] * 3
        self.dax = self.day = self.daz = 0.0
        self.moving = False

    def motion(self, t_s):
        if t_s >= self.next_burst and self.burst_end < t_s:
            self.burst_end = t_s + 3.0 + random.random() * 2.5
            self.amp = 0.05 + random.random() * 0.13
            self.freq = 1.3 + random.random() * 1.5
            self.ph = [random.random() * 6.28 for _ in range(3)]
            self.next_burst = self.burst_end + 15.0 + random.random() * 20.0
        self.moving = t_s < self.burst_end
        if self.moving:
            env = min(1.0, (self.burst_end - t_s) / 0.5)
            w = 2 * math.pi * self.freq * t_s
            self.dax = self.amp * env * math.sin(w + self.ph[0])
            self.day = 0.6 * self.amp * env * math.sin(w + self.ph[1])
            self.daz = 0.9 * self.amp * env * math.sin(w + self.ph[2])
        else:
            self.dax = self.day = self.daz = 0.0

    def mpu(self):
        k = 60.0 if self.moving else 0.0
        a = max(self.amp, 1e-6)
        return (int((0.03 + self.dax + gauss(0, 0.004)) * 16384),
                int((-0.02 + self.day + gauss(0, 0.004)) * 16384),
                int((1.0 + self.daz + gauss(0, 0.004)) * 16384),
                int((k * self.dax / a + gauss(0, 0.4)) * 131),
                int((k * self.day / a + gauss(0, 0.4)) * 131),
                int(gauss(0, 0.4) * 131))

    def ppg(self, t_ms):
        el = t_ms - self.beat0
        if el >= self.period:
            self.beat0 = t_ms
            self.period = max(300.0, gauss(self.base, self.c["sdnn"]))
            el = 0.0
        shape = beat_shape(el / self.period, self.c)
        t_s = t_ms / 1000.0
        breath = 900.0 * math.sin(2 * math.pi * 0.22 * t_s)
        self.dbuf.append((self.dax, self.day, self.daz))
        d0, d1, d2 = self.dbuf.pop(0)
        art = 8000.0 * (0.8 * d0 + 0.4 * d1 + 1.0 * d2)
        ir = 100000 + breath + 3000.0 * shape + art + gauss(0, 150)
        red = 60000 + breath * 0.6 + 1000.0 * shape + art * 0.35 + gauss(0, 90)
        return int(ir), int(red)

    def gsr(self, t_s):
        if random.random() < self.scr_rate / 100.0:
            self.scr.append((t_s, 0.25 + random.random() * 0.45))
        self.scr = [e for e in self.scr if t_s - e[0] < 25.0]
        g = self.tonic0 + 0.3 * math.sin(2 * math.pi * t_s / 90.0)
        for t0, amp in self.scr:
            dt = t_s - t0
            g += amp * 1.6 * (math.exp(-dt / 4.0) - math.exp(-dt / 0.8))
        return conductance_to_raw12(g + gauss(0, 0.01))


# ================================== main ======================================
def main():
    need_i2c = (not SIM_PPG) or (not SIM_MPU)
    i2c = I2C(0, scl=Pin(22), sda=Pin(21), freq=400000) if need_i2c else None
    found = i2c.scan() if i2c else []

    ppg = mpu = gsr = None
    if not SIM_PPG:
        if 0x57 not in found:
            print("ERROR: MAX30102 not found on I2C. Devices seen:", [hex(a) for a in found])
            print("Check wiring, or set SIM_PPG = True to simulate it.")
            return
        ppg = MAX30102(i2c)
    if not SIM_MPU:
        addr = 0x68 if 0x68 in found else (0x69 if 0x69 in found else None)
        if addr is None:
            print("ERROR: MPU6050 not found on I2C. Devices seen:", [hex(a) for a in found])
            print("Check wiring, or set SIM_MPU = True to simulate it.")
            return
        mpu = MPU6050(i2c, addr)
    if not SIM_GSR:
        gsr = GSR(GSR_PIN)

    sim = Simulator() if (SIM_PPG or SIM_GSR or SIM_MPU) else None
    print("#SIM ppg=%d gsr=%d mpu=%d" % (SIM_PPG, SIM_GSR, SIM_MPU))
    if sim:
        print("SIMULATED SENSOR(S) - profile:", sim.name, "stress:", sim.stress)
    print("READY")

    t_start = time.ticks_ms()
    sim_t = 0.0                      # simulated clock in ms (advances 10 ms/sample)
    next_t = time.ticks_ms()

    while True:
        # ---------- get PPG sample(s) ----------
        if SIM_PPG:
            now = time.ticks_ms()
            if time.ticks_diff(now, next_t) < 0:
                time.sleep_ms(1)
                continue
            next_t = time.ticks_add(next_t, SAMPLE_PERIOD_MS)
            batch = [None]                                   # one synthetic sample
        else:
            try:
                n = ppg.available()
            except OSError:
                continue
            if n == 0:
                time.sleep_ms(1)
                continue
            try:
                batch = ppg.read_samples(n)
            except OSError:
                continue

        now = time.ticks_ms()
        t_ms_now = time.ticks_diff(now, t_start)
        t_s = t_ms_now / 1000.0
        if sim:
            sim.motion(t_s)

        # ---------- other sensors (read once per batch) ----------
        try:
            mpu_vals = sim.mpu() if SIM_MPU else mpu.read()
        except OSError:
            mpu_vals = (0, 0, 0, 0, 0, 0)
        gsr_val = sim.gsr(t_s) if SIM_GSR else gsr.read()

        # ---------- emit one line per PPG sample ----------
        nb = len(batch)
        for i in range(nb):
            t_i = t_ms_now - (nb - 1 - i) * SAMPLE_PERIOD_MS      # back-date queued samples
            if SIM_PPG:
                ir, red = sim.ppg(t_i)
            else:
                ir, red = batch[i]
            print("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d" % (
                t_i, ir, red, gsr_val,
                mpu_vals[0], mpu_vals[1], mpu_vals[2], mpu_vals[3], mpu_vals[4], mpu_vals[5]))


main()
