"""
sensor_hub.py
=============
Collects the live multi-sensor stream from the ESP32 (or the built-in demo
generator) into rolling buffers that the GUI/analysis threads can snapshot.

Serial protocol (one line per sample, ~100 Hz, 115200 baud):

    millis,ir,red,gsr,ax,ay,az,gx,gy,gz

Other lines are handled too:
    #SIM ppg=1 gsr=0 mpu=1   -> which channels the firmware is simulating
    READY / WARNING... / ERROR...  -> shown in the status log
Old 3-field lines (millis,ir,red) from the previous firmware still work;
GSR and MPU6050 channels are then simply zero.
"""

import collections
import threading
import time

import numpy as np

import sim_source

try:
    import serial
except ImportError:  # the GUI shows a friendly message in this case
    serial = None

BAUD_RATE = 115200
CHANNELS = ["t_ms", "ir", "red", "gsr", "ax", "ay", "az", "gx", "gy", "gz"]


def parse_line(line):
    """Returns ('data', row) | ('meta', {...}) | ('msg', text) | None."""
    line = line.strip()
    if not line:
        return None
    if line.startswith("#SIM"):
        flags = {}
        for tok in line.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                flags[k] = (v == "1")
        return ("meta", flags)
    parts = line.split(",")
    if len(parts) in (3, 10):
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            return ("msg", line) if not line[0].isdigit() else None
        if len(vals) == 3:
            vals += [0.0] * 7
        return ("data", vals)
    if line[0].isdigit() or line[0] == "-":
        return None  # corrupted numeric line (partial) - ignore silently
    return ("msg", line)


class SensorHub:
    def __init__(self, buffer_s=65, fs_nominal=100):
        self.lock = threading.Lock()
        self.maxlen = int(buffer_s * fs_nominal * 1.25)
        self.buf = {c: collections.deque(maxlen=self.maxlen) for c in CHANNELS}
        self.total = 0
        self.simulated = set()          # channel groups being simulated: ppg / gsr / mpu
        self.messages = collections.deque(maxlen=200)
        self.last_rx = 0.0
        self.error = None
        self._rec = None

    # ---- writer side ----
    def push(self, row):
        with self.lock:
            for c, v in zip(CHANNELS, row):
                self.buf[c].append(v)
            self.total += 1
            self.last_rx = time.time()
            if self._rec:
                self._rec.write(",".join(f"{v:g}" for v in row) + "\n")

    def post(self, text):
        self.messages.append(text)

    def clear(self):
        with self.lock:
            for c in CHANNELS:
                self.buf[c].clear()
            self.total = 0
            self.simulated = set()
            self.error = None

    # ---- reader side ----
    def snapshot(self):
        with self.lock:
            return {c: np.fromiter(self.buf[c], dtype=float, count=len(self.buf[c])) for c in CHANNELS}

    def rate_hz(self):
        with self.lock:
            n = len(self.buf["t_ms"])
            if n < 20:
                return 0.0
            t = self.buf["t_ms"]
            span = (t[-1] - t[-min(n, 300)]) / 1000.0
            return (min(n, 300) - 1) / span if span > 0 else 0.0

    # ---- CSV recording ----
    def start_recording(self, path):
        with self.lock:
            self._rec = open(path, "w", buffering=1)
            self._rec.write(",".join(CHANNELS) + "\n")

    def stop_recording(self):
        with self.lock:
            if self._rec:
                self._rec.close()
                self._rec = None

    @property
    def recording(self):
        return self._rec is not None


class SerialSource(threading.Thread):
    def __init__(self, port, hub):
        super().__init__(daemon=True)
        self.port, self.hub = port, hub
        self._stop_evt = threading.Event()

    def run(self):
        if serial is None:
            self.hub.error = "pyserial is not installed (pip install pyserial)"
            return
        try:
            ser = serial.Serial(self.port, BAUD_RATE, timeout=1)
        except Exception as e:  # port busy (Thonny?), wrong port, permissions...
            self.hub.error = f"Cannot open {self.port}: {e}  (is Thonny still connected?)"
            return
        self.hub.post(f"Connected to {self.port} @ {BAUD_RATE}")
        try:
            while not self._stop_evt.is_set():
                try:
                    raw = ser.readline().decode("utf-8", errors="ignore")
                except Exception as e:
                    self.hub.error = f"Serial read failed: {e}"
                    break
                parsed = parse_line(raw)
                if not parsed:
                    continue
                kind, payload = parsed
                if kind == "data":
                    self.hub.push(payload)
                elif kind == "meta":
                    self.hub.simulated = {k for k, v in payload.items() if v}
                else:
                    self.hub.post(payload)
        finally:
            try:
                ser.close()
            except Exception:
                pass

    def stop(self):
        self._stop_evt.set()


class DemoSource(threading.Thread):
    """Feeds the hub from sim_source.SimGenerator in real time (no hardware needed)."""
    def __init__(self, hub, fs=100.0):
        super().__init__(daemon=True)
        self.hub, self.fs = hub, fs
        self._stop_evt = threading.Event()

    def run(self):
        gen = sim_source.SimGenerator(fs=self.fs)
        self.hub.simulated = {"ppg", "gsr", "mpu"}
        self.hub.post(f"DEMO source running (profile '{gen.profile_name}', "
                      f"{'stressed' if gen.stress else 'calm'}) - synthetic data")
        t0, n = time.perf_counter(), 0
        while not self._stop_evt.is_set():
            due = int((time.perf_counter() - t0) * self.fs)
            while n < due:
                self.hub.push(gen.next_sample())
                n += 1
            time.sleep(0.005)

    def stop(self):
        self._stop_evt.set()
