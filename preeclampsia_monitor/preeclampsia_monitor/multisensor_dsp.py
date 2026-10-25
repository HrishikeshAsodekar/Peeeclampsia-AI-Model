"""
multisensor_dsp.py
===================
Real-time, multi-sensor signal processing + decision logic (no GUI, no serial).

Sensors:
  MAX30102 -> PPG (IR + RED)      MPU6050 -> accel/gyro (motion reference)
  Grove GSR -> skin conductance   (all arrive through one ESP32 serial stream)

Pipeline (re-run on a rolling window every ~0.5 s):
  1. Estimate sample rate, detect finger presence
  2. MPU6050 -> dynamic acceleration, motion level, per-sample motion mask
  3. PPG: detrend -> band-pass 0.5-8 Hz -> NLMS adaptive noise cancellation
     (accelerometer axes are the "noise reference")
  4. Beat detection -> HR / SDNN / RMSSD / pNN50 -> morphology -> AIx, notch
     -> Stiffness Proxy Index (re-uses stiffness_dsp.py unchanged)
  5. SpO2 (ratio-of-ratios, computed only on still segments)
  6. GSR: raw ADC -> conductance (uS) -> tonic/phasic split -> SCR peaks
  7. Fusion decision: combines everything + reliability gating
  8. Context text for the Ollama (Qwen) assistant

The decision is made HERE, deterministically. The LLM only explains it.
Educational demo - NOT a medical device.
"""

import numpy as np
from scipy import signal as sig
from scipy.ndimage import median_filter, uniform_filter1d, maximum_filter1d
from numpy.lib.stride_tricks import sliding_window_view

import stiffness_dsp as sd

# ---------------------------------------------------------------- constants
ACC_LSB_PER_G = 16384.0        # MPU6050 +/-2 g
GYRO_LSB_PER_DPS = 131.0       # MPU6050 +/-250 deg/s
FINGER_MIN_IR_DC = 20000.0     # IR below this -> no finger on MAX30102
ANALYSIS_WINDOW_S = 25.0       # PPG window
GSR_WINDOW_S = 60.0            # GSR is slow -> longer window
MIN_ANALYSIS_S = 12.0          # need this much data before analysing
MOTION_STILL_G = 0.03          # dynamic accel RMS below this = still
MOTION_HEAVY_G = 0.12          # above this = too much motion for a verdict
GSR_MIN_CONTACT_US = 0.5       # below this the electrodes are probably not touching skin
SCR_PROMINENCE_US = 0.03       # min phasic peak size counted as a skin-conductance response
NLMS_TAPS = 8
NLMS_MU = 0.25

STATUS_COLORS = {
    "GOOD": "#2E7D32", "ATTENTION": "#F57C00", "ALERT": "#C62828",
    "HOLD STILL": "#546E7A", "NO FINGER": "#546E7A", "WARMING UP": "#78909C",
}


# ---------------------------------------------------------------- GSR helpers
def gsr_raw_to_uS(raw12):
    """Seeed's Grove GSR formula (written for 10-bit/Vcc ADC), applied to the
    ESP32's 12-bit reading / 4. Ratiometric, so it also works at 3.3 V.
    Result is APPROXIMATE skin conductance in microsiemens - use it for
    relative changes, not absolute clinical values (ESP32 ADC is non-linear)."""
    r10 = np.clip(np.asarray(raw12, dtype=float) / 4.0, 0.0, 505.0)
    res_ohm = (1024.0 + 2.0 * r10) * 10000.0 / (512.0 - r10)
    return 1e6 / res_ohm


# ---------------------------------------------------------------- motion + NLMS
def compute_motion(acc_g, gyr_dps, fs):
    """acc_g: (N,3) in g, gyr_dps: (N,3). Returns dict with per-sample arrays."""
    nyq = fs / 2.0
    b, a = sig.butter(2, 0.3 / nyq, btype="high")
    dyn = np.column_stack([sig.filtfilt(b, a, acc_g[:, k]) for k in range(3)])
    dyn_mag = np.sqrt(np.sum(dyn ** 2, axis=1))
    gyr_c = gyr_dps - np.median(gyr_dps, axis=0)
    gyr_mag = np.sqrt(np.sum(gyr_c ** 2, axis=1))
    env = np.sqrt(uniform_filter1d(dyn_mag ** 2, size=max(int(0.5 * fs), 1), mode="nearest"))
    strict = env > MOTION_STILL_G                     # adapt the canceller only here
    mask = maximum_filter1d(strict.astype(np.uint8),  # slightly widened: "treat as moving"
                            size=max(int(0.6 * fs), 1)).astype(bool)
    return {"dyn": dyn, "dyn_mag": dyn_mag, "gyr_mag": gyr_mag, "env": env, "mask": mask,
            "adapt": strict}


def motion_level(acc_rms_g, gyr_rms_dps):
    if acc_rms_g >= MOTION_HEAVY_G or gyr_rms_dps > 60:
        return "Heavy"
    if acc_rms_g >= MOTION_STILL_G or gyr_rms_dps > 12:
        return "Light"
    return "Still"


def nlms_motion_cancel(d, refs, mask=None, taps=NLMS_TAPS, mu=NLMS_MU):
    """
    Adaptive noise canceller (Normalised LMS).
      d    : (N,)   band-passed PPG  = pulse + motion artifact
      refs : (N,K)  band-passed accelerometer axes (noise reference)
    The filter learns how the motion reference leaks into the PPG, predicts
    that leakage, and subtracts it. The error signal e = d - prediction IS the
    cleaned PPG. Weights only adapt while the MPU6050 says we are moving, so
    the filter never "learns" to cancel the real pulse during still periods.
    """
    n, k = refs.shape
    padded = np.vstack([np.zeros((taps - 1, k)), refs])
    x_mat = sliding_window_view(padded, taps, axis=0).reshape(n, k * taps)
    w = np.zeros(k * taps)
    out = np.empty(n)
    # Regularisation floor: without it, tiny reference power (sensor noise at the edges of a
    # movement) makes the normalised step huge and the weights blow up.
    eps = k * taps * MOTION_STILL_G ** 2
    for i in range(n):
        x = x_mat[i]
        e = d[i] - w @ x
        out[i] = e
        if mask is None or mask[i]:
            w += (mu * e / (eps + x @ x)) * x
    return out


def bandpass_response(fs, low=0.5, high=8.0, order=3):
    nyq = fs / 2.0
    b, a = sig.butter(order, [max(low / nyq, 0.001), min(high / nyq, 0.99)], btype="band")
    w, h = sig.freqz(b, a, worN=1024, fs=fs)
    return w, 20 * np.log10(np.maximum(np.abs(h), 1e-6))


# ---------------------------------------------------------------- beat detection
def spectral_hr_hint(x, fs):
    """Dominant cardiac frequency (bpm) from the PSD, with a harmonic check
    (if the 2nd harmonic dominates, f/2 is taken as the heart rate)."""
    nper = min(len(x), int(10 * fs))
    f, p = sig.welch(x, fs, nperseg=nper, nfft=4096)
    band = (f >= 0.7) & (f <= 3.0)
    if not band.any():
        return None, f, p
    fb, pb = f[band], p[band]
    f0 = fb[np.argmax(pb)]
    half = f0 / 2.0
    if half >= 0.7:
        i_half = np.argmin(np.abs(f - half))
        if p[max(i_half - 3, 0):i_half + 4].max() > 0.4 * pb.max():
            f0 = half
    return float(f0 * 60.0), f, p


def detect_beats_adaptive(x, fs, hr_hint_bpm):
    """Like stiffness_dsp.detect_beats, but the minimum peak spacing is set from the
    measured heart rate (65% of one beat period), which rejects the dicrotic wave
    as a false extra beat for any heart rate, not just <150 bpm."""
    cap = fs * 60.0 / sd.MAX_DETECTABLE_HR_BPM
    dist = int(max(cap, 0.65 * fs * 60.0 / hr_hint_bpm)) if hr_hint_bpm else int(cap)
    peaks, _ = sig.find_peaks(x, distance=max(dist, 1), prominence=np.std(x) * 0.3)
    troughs = []
    for i in range(len(peaks) - 1):
        seg = x[peaks[i]:peaks[i + 1]]
        troughs.append(peaks[i] + int(np.argmin(seg)) if len(seg) >= 3 else None)
    return peaks, troughs


# ---------------------------------------------------------------- GSR analysis
def analyze_gsr(gsr_raw, fs):
    """Tonic (slow level) / phasic (fast responses) decomposition + SCR counting."""
    out = {"has": False}
    if len(gsr_raw) < int(10 * fs) or not np.any(gsr_raw > 0):
        return out
    step = max(int(round(fs / 10.0)), 1)
    m = len(gsr_raw) // step
    g_us = gsr_raw_to_uS(gsr_raw[len(gsr_raw) - m * step:])
    g10 = g_us.reshape(m, step).mean(axis=1)          # ~10 Hz, also a crude low-pass
    fs10 = fs / step
    k = min(int(8 * fs10) | 1, (m - 1) | 1)
    tonic = median_filter(g10, size=max(k, 3), mode="nearest")
    phasic = g10 - tonic
    peaks, _ = sig.find_peaks(phasic, prominence=SCR_PROMINENCE_US, distance=max(int(1.5 * fs10), 1))
    dur_s = m / fs10
    scr_rate = len(peaks) / (dur_s / 60.0)
    t_rel = (np.arange(m) - (m - 1)) / fs10
    slope = float(np.polyfit(t_rel / 60.0, tonic, 1)[0]) if m > 5 else 0.0   # uS per minute
    score = 60.0 * np.clip(scr_rate / 8.0, 0, 1) + 40.0 * np.clip(max(slope, 0.0) / 0.5, 0, 1)
    level = "Low" if score < 25 else ("Moderate" if score < 55 else "High")
    out.update({
        "has": True, "contact": bool(np.mean(g10[-int(5 * fs10):]) > GSR_MIN_CONTACT_US),
        "t": t_rel, "g": g10, "tonic": tonic, "phasic": phasic, "scr_idx": peaks,
        "level_us": float(tonic[-1]), "scr_count": int(len(peaks)), "scr_rate": float(scr_rate),
        "slope_us_min": slope, "arousal_score": float(score), "arousal": level,
        "window_s": float(dur_s),
    })
    return out


# ---------------------------------------------------------------- SpO2 on still segments
def spo2_still(ir_raw, red_raw, ir_bp, red_bp, mask, fs):
    keep = ~mask if mask is not None else np.ones(len(ir_bp), dtype=bool)
    if keep.sum() < 6 * fs:
        return None
    dc_ir, dc_red = np.mean(ir_raw), np.mean(red_raw)
    ac_ir, ac_red = np.std(ir_bp[keep]), np.std(red_bp[keep])
    if dc_ir <= 0 or dc_red <= 0 or ac_ir <= 0:
        return None
    r = (ac_red / dc_red) / (ac_ir / dc_ir)
    return float(np.clip(110.0 - 25.0 * r, 70.0, 100.0))


# ---------------------------------------------------------------- main analysis
def analyze_window(snap):
    """snap: dict of equal-length numpy arrays (t_ms, ir, red, gsr, ax..gz).
    Returns a result dict (always has 'ok' and 'msg')."""
    res = {"ok": False, "msg": "Waiting for data..."}
    t_ms = snap["t_ms"]
    n_all = len(t_ms)
    if n_all < 200:
        return res
    fs = sd.estimate_fs(t_ms)
    if not (20.0 <= fs <= 500.0):
        fs = sd.ASSUMED_FS_FALLBACK
    n_win = int(ANALYSIS_WINDOW_S * fs)
    lo = max(0, n_all - n_win)
    ir, red = snap["ir"][lo:], snap["red"][lo:]
    n = len(ir)
    dur = n / fs
    res.update(fs=fs, n=n, duration_s=dur)
    if dur < MIN_ANALYSIS_S:
        res["msg"] = f"Warming up... {dur:.0f}/{MIN_ANALYSIS_S:.0f} s of data"
        res["status_hint"] = "WARMING UP"
        return res

    finger = bool(np.mean(ir[-int(2 * fs):]) > FINGER_MIN_IR_DC)
    res["finger"] = finger

    # ---- motion ----
    acc_raw = np.column_stack([snap[k][lo:] for k in ("ax", "ay", "az")])
    gyr_raw = np.column_stack([snap[k][lo:] for k in ("gx", "gy", "gz")])
    has_mpu = bool(np.any(acc_raw != 0))
    if has_mpu:
        mot = compute_motion(acc_raw / ACC_LSB_PER_G, gyr_raw / GYRO_LSB_PER_DPS, fs)
    else:
        mot = {"dyn": np.zeros((n, 3)), "dyn_mag": np.zeros(n), "gyr_mag": np.zeros(n),
               "env": np.zeros(n), "mask": np.zeros(n, dtype=bool),
               "adapt": np.zeros(n, dtype=bool)}
    k5 = int(5 * fs)
    acc_rms = float(np.sqrt(np.mean(mot["dyn_mag"][-k5:] ** 2)))
    gyr_rms = float(np.sqrt(np.mean(mot["gyr_mag"][-k5:] ** 2)))
    res["motion"] = {"has": has_mpu, "acc_rms_g": acc_rms, "gyr_rms_dps": gyr_rms,
                     "level": motion_level(acc_rms, gyr_rms) if has_mpu else "n/a",
                     "pct_moving": float(100.0 * np.mean(mot["mask"]))}

    # ---- PPG: detrend -> band-pass -> adaptive cancellation ----
    ir_det, red_det = sig.detrend(ir), sig.detrend(red)
    ir_bp = sd.bandpass_filter(ir_det, fs)
    red_bp = sd.bandpass_filter(red_det, fs)
    if has_mpu:
        refs_bp = np.column_stack([sd.bandpass_filter(acc_raw[:, k] / ACC_LSB_PER_G, fs) for k in range(3)])
        clean = nlms_motion_cancel(ir_bp, refs_bp, mot["adapt"])
    else:
        clean = ir_bp.copy()
    mask = mot["mask"]
    reduction_db = None
    if has_mpu and mask.sum() > int(0.5 * fs):
        p_b, p_a = np.var(ir_bp[mask]), np.var(clean[mask])
        if p_a > 1e-9 and p_b > 1e-9:
            reduction_db = float(10 * np.log10(p_b / p_a))

    # ---- beats and features ----
    hr_hint, f_psd, p_clean_hint = spectral_hr_hint(clean, fs)
    peaks, troughs = detect_beats_adaptive(clean, fs, hr_hint)
    hrv = sd.compute_hrv(peaks, fs)
    morph = sd.aggregate_morphology(sd.extract_beat_morphology(clean, fs, peaks, troughs))
    quality = sd.assess_signal_quality(ir_det, clean, peaks, fs)
    index = sd.compute_stiffness_index(hrv, morph)
    category = sd.classify_index(index)
    spo2 = spo2_still(ir, red, ir_bp, red_bp, mask if has_mpu else None, fs)

    # ---- spectrum (FFT/PSD) before vs after ----
    nper = min(n, int(10 * fs))
    f, p_raw = sig.welch(ir_det, fs, nperseg=nper, nfft=4096)
    _, p_clean = sig.welch(clean, fs, nperseg=nper, nfft=4096)
    band = (f >= 0.7) & (f <= 3.0)
    hr_fft = hr_hint

    # ---- GSR ----
    n_g = int(GSR_WINDOW_S * fs)
    gsr = analyze_gsr(snap["gsr"][max(0, n_all - n_g):], fs)

    t_rel = (np.arange(n) - (n - 1)) / fs
    res.update(ok=True, msg="OK", t=t_rel, ir_bp=ir_bp, ppg_clean=clean, peaks=peaks,
               motion_arr=mot, hrv=hrv, morph=morph, quality=quality, index=index,
               category=category, spo2=spo2, gsr=gsr, reduction_db=reduction_db,
               spectrum={"f": f, "raw": p_raw, "clean": p_clean, "hr_fft_bpm": hr_fft})
    return res


# ---------------------------------------------------------------- decision engine
def check_red_flags(text):
    low = (text or "").lower()
    return [s for s in sd.RED_FLAG_SYMPTOMS if s in low]


def make_decision(res, reported_symptoms=None):
    """Fuse all sensors into one transparent decision. Returns a dict:
    status, headline, reasons[], actions[], reliability (0-100), stress."""
    symptoms = list(reported_symptoms or [])
    d = {"status": "WARMING UP", "headline": "Collecting data...", "reasons": [], "actions": [],
         "reliability": 0, "stress": "n/a", "symptoms": symptoms}

    def with_symptoms(dec):
        if symptoms:
            dec["status"] = "ALERT"
            dec["headline"] = "Symptoms reported - please see a doctor soon"
            dec["reasons"].insert(0, "You reported: " + ", ".join(symptoms) +
                                  ". Real symptoms outrank any sensor reading.")
            dec["actions"].insert(0, "Contact a doctor soon. If you have severe chest pain, "
                                     "trouble breathing or fainting, get emergency help now.")
        return dec

    if not res or not res.get("ok"):
        d["reasons"].append((res or {}).get("msg", "Waiting for data..."))
        return with_symptoms(d)

    reasons, actions = [], []
    sev = 0                                   # 0 good, 1 attention, 2 alert
    rel = 100.0
    mo, q, hrv, g = res["motion"], res["quality"], res["hrv"], res["gsr"]

    # ---- reliability gating ----
    if not res["finger"]:
        d.update(status="NO FINGER", headline="No finger detected on the MAX30102", reliability=0)
        d["reasons"].append("IR level is very low - the finger is not covering the sensor.")
        d["actions"].append("Rest a fingertip gently but firmly on the sensor.")
        return with_symptoms(d)
    if mo["level"] == "Heavy":
        d.update(status="HOLD STILL", headline="Too much movement for a reliable reading", reliability=10)
        d["reasons"].append(f"MPU6050 motion is {mo['acc_rms_g']:.2f} g RMS (limit {MOTION_HEAVY_G} g). "
                            "The adaptive filter cannot fully repair this much artifact, so no verdict is given.")
        d["actions"].append("Keep the hand still for ~10 seconds.")
        return with_symptoms(d)
    if mo["level"] == "Light":
        rel -= 15
        reasons.append("Light movement detected - adaptive filter is active, confidence slightly reduced.")
    bq = q.get("beat_quality_pct")
    if bq is not None and bq < 90:
        rel -= (90 - bq) * 0.8
        reasons.append(f"Beat-to-beat regularity is only {bq:.0f}% - possible mis-detected beats.")
    if hrv is None:
        d.update(status="HOLD STILL", headline="Not enough clean heartbeats yet", reliability=max(rel - 50, 5))
        d["reasons"] = reasons + ["Fewer than 4 stable beats found in the window."]
        d["actions"].append("Press the finger more steadily on the sensor and wait a few seconds.")
        return with_symptoms(d)

    hr = hrv["hr_bpm"]
    rmssd = hrv["rmssd_ms"]

    # ---- physiological rules ----
    spo2 = res.get("spo2")
    if spo2 is not None and spo2 < 92:
        sev = max(sev, 1)
        reasons.append(f"SpO2 estimate {spo2:.1f}% is low - but this formula is uncalibrated, so treat it "
                       "as a prompt to re-check with a proper pulse oximeter, not as a diagnosis.")
        actions.append("Re-measure SpO2 with a certified pulse oximeter.")
    if mo["level"] == "Still":
        if hr > 130:
            sev = max(sev, 2)
            reasons.append(f"Resting heart rate {hr:.0f} bpm is very high while you are still.")
        elif hr > 100:
            sev = max(sev, 1)
            reasons.append(f"Resting heart rate {hr:.0f} bpm is above the usual 60-100 range.")
        elif hr < 45:
            sev = max(sev, 1)
            reasons.append(f"Heart rate {hr:.0f} bpm is below 45 (can be normal in very fit people).")
    cat = res["category"]
    if cat == "High":
        sev = max(sev, 1)
        reasons.append(f"Stiffness Proxy Index {res['index']:.0f}/100 -> High: early/strong reflected "
                       "wave and low HRV.")
        actions.append("Book a routine vascular/cardiovascular check-up (not an emergency).")
    elif cat == "Moderate":
        reasons.append(f"Stiffness Proxy Index {res['index']:.0f}/100 -> Moderate: worth tracking over sessions.")
    elif cat == "Low":
        reasons.append(f"Stiffness Proxy Index {res['index']:.0f}/100 -> Low.")
    else:
        rel -= 20
        reasons.append("Dicrotic notch not found - stiffness index undetermined for this window.")

    # ---- GSR / autonomic state ----
    stress_pts = 0
    if g.get("has") and g.get("contact"):
        if g["arousal"] == "High":
            stress_pts += 2
        elif g["arousal"] == "Moderate":
            stress_pts += 1
        if hr > 90:
            stress_pts += 1
        if rmssd < 20:
            stress_pts += 1
        d["stress"] = "Low" if stress_pts <= 1 else ("Moderate" if stress_pts == 2 else "High")
        reasons.append(f"GSR: {g['scr_rate']:.1f} skin-conductance responses/min, tonic {g['level_us']:.1f} uS "
                       f"-> arousal {g['arousal']}. Combined stress estimate: {d['stress']}.")
        if d["stress"] == "High":
            sev = max(sev, 1)
            actions.append("Try 2 minutes of slow breathing (about 6 breaths/min), then measure again.")
        if g["arousal"] != "Low" and cat in ("High", "Moderate"):
            rel -= 10
            reasons.append("High sympathetic arousal narrows finger blood vessels and can distort the "
                           "pulse shape, so the stiffness reading may be exaggerated. Re-test when calm.")
    elif g.get("has"):
        reasons.append("GSR electrodes do not seem to touch skin - stress estimate skipped.")
    else:
        reasons.append("No GSR data - stress estimate skipped.")

    rel = float(np.clip(rel, 0, 100))
    d["reliability"] = rel
    d["reasons"], d["actions"] = reasons, actions
    if sev == 0:
        d["status"], d["headline"] = "GOOD", "Readings look reassuring (screening only)"
        if not actions:
            d["actions"].append("No action needed. Re-check occasionally.")
    elif sev == 1:
        d["status"], d["headline"] = "ATTENTION", "Some readings deserve attention"
    else:
        d["status"], d["headline"] = "ALERT", "Abnormal pattern - consider seeing a doctor"
        actions.append("Rest, re-measure after a few minutes; if it persists, consult a doctor.")
    return with_symptoms(d)


# ---------------------------------------------------------------- AI context
def build_ai_context(res, decision, trend_text="", simulated_channels=None):
    L = []
    if simulated_channels:
        L.append("NOTE: these channels are SIMULATED (fake test data): " + ", ".join(sorted(simulated_channels)))
    if not res or not res.get("ok"):
        L.append("No analysed live data yet (" + (res or {}).get("msg", "no stream") + ").")
    else:
        h, m, q, g, mo = res["hrv"], res["morph"], res["quality"], res["gsr"], res["motion"]
        if h:
            L.append(f"Heart rate {h['hr_bpm']:.0f} bpm; SDNN {h['sdnn_ms']:.1f} ms; "
                     f"RMSSD {h['rmssd_ms']:.1f} ms; pNN50 {h['pnn50_pct']:.1f}%")
        if res.get("spo2") is not None:
            L.append(f"SpO2 estimate {res['spo2']:.1f}% (uncalibrated formula)")
        if m and m.get("augmentation_index") is not None:
            L.append(f"Augmentation index proxy {m['augmentation_index']:.3f}; dicrotic notch at "
                     f"{m['notch_frac'] * 100:.0f}% of falling segment; rise {m['rise_time_ms']:.0f} ms; "
                     f"pulse width {m['pulse_width_ms'] if m['pulse_width_ms'] else float('nan'):.0f} ms")
        if res["index"] is not None:
            L.append(f"Stiffness Proxy Index {res['index']:.0f}/100 -> {res['category']}")
        L.append(f"Signal quality: SNR {q['snr_db']:.1f} dB, beat regularity "
                 f"{q['beat_quality_pct'] if q['beat_quality_pct'] is not None else float('nan'):.0f}%")
        if mo["has"]:
            L.append(f"Motion (MPU6050): {mo['level']}, {mo['acc_rms_g']:.3f} g RMS, gyro {mo['gyr_rms_dps']:.1f} dps"
                     + (f"; adaptive filter cut motion-segment noise by {res['reduction_db']:.1f} dB"
                        if res.get("reduction_db") is not None else ""))
        if g.get("has"):
            L.append(f"GSR: tonic {g['level_us']:.2f} uS, {g['scr_rate']:.1f} SCR/min, trend "
                     f"{g['slope_us_min']:+.2f} uS/min -> arousal {g['arousal']}"
                     + ("" if g["contact"] else " (electrode contact doubtful)"))
    L.append(f"PROGRAM DECISION (final, do not change): {decision['status']} - {decision['headline']}; "
             f"reliability {decision['reliability']:.0f}%; stress estimate {decision['stress']}")
    for r in decision["reasons"]:
        L.append("  reason: " + r)
    for a in decision["actions"]:
        L.append("  action: " + a)
    if decision.get("symptoms"):
        L.append("USER-REPORTED RED-FLAG SYMPTOMS: " + ", ".join(decision["symptoms"]))
    if trend_text:
        L.append("Recent trend: " + trend_text)
    return "\n".join(L)
