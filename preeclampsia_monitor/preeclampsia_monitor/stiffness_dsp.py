"""
stiffness_dsp.py
=================
Pure DSP / feature-extraction / decision logic for the Vascular
Stiffness DSP Demo. No GUI, no serial I/O here - this module only
takes numpy arrays in and returns numbers/dicts out, which makes it
easy to test independently of Tkinter and easy to reuse (e.g. from a
Jupyter notebook, a script that batch-processes saved recordings, or
a future ML training pipeline).

See arterial_stiffness_app.py for the GUI that uses this module, and
the module docstring there for the full honesty/limitations notes.
"""

import numpy as np
from scipy import signal as sig

# numpy 2.x renamed trapz -> trapezoid; support both installed versions
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

ASSUMED_FS_FALLBACK = 100.0
MAX_DETECTABLE_HR_BPM = 150  # caps beat-detection distance; see detect_beats()


# --------------------------------------------------------------------------
# Core DSP helpers
# --------------------------------------------------------------------------

def estimate_fs(t_ms):
    t_ms = np.asarray(t_ms, dtype=float)
    if len(t_ms) < 5:
        return ASSUMED_FS_FALLBACK
    dt = np.diff(t_ms)
    dt = dt[dt > 0]
    if len(dt) == 0:
        return ASSUMED_FS_FALLBACK
    median_dt_s = np.median(dt) / 1000.0
    if median_dt_s <= 0:
        return ASSUMED_FS_FALLBACK
    return 1.0 / median_dt_s


def bandpass_filter(x, fs, low=0.5, high=8.0, order=3):
    nyq = fs / 2.0
    low_n = max(low / nyq, 0.001)
    high_n = min(high / nyq, 0.99)
    b, a = sig.butter(order, [low_n, high_n], btype="band")
    return sig.filtfilt(b, a, x)


def detect_beats(ppg_filtered, fs):
    """
    Detect systolic peaks and the troughs ("feet") between them.
    Returns (peaks, troughs) where troughs[i] lies between peaks[i]
    and peaks[i+1] - i.e. troughs[i] is the end of cardiac cycle i /
    onset of cycle i+1.

    Distance cap: MAX_DETECTABLE_HR_BPM (150 bpm) is used instead of a
    higher physiological maximum because it also has to be long enough
    to reject the dicrotic (secondary) wave as a false extra beat. This
    is a limitation worth knowing: a genuinely very fast heart rate
    (>150 bpm) would not be tracked correctly by this demo pipeline.
    """
    min_distance = max(int(fs * 60.0 / MAX_DETECTABLE_HR_BPM), 1)
    peaks, _ = sig.find_peaks(ppg_filtered, distance=min_distance,
                               prominence=np.std(ppg_filtered) * 0.3)
    troughs = []
    for i in range(len(peaks) - 1):
        seg = ppg_filtered[peaks[i]:peaks[i + 1]]
        if len(seg) < 3:
            troughs.append(None)
            continue
        troughs.append(peaks[i] + int(np.argmin(seg)))
    return peaks, troughs


def compute_hrv(peaks, fs):
    """SDNN, RMSSD, pNN50 from beat-to-beat intervals, with the first
    and last interval trimmed (they're usually partial/edge artifacts
    of the recording window, standard practice in short-term HRV)."""
    if len(peaks) < 4:
        return None
    ibi_ms = np.diff(peaks) / fs * 1000.0
    ibi_trimmed = ibi_ms[1:-1] if len(ibi_ms) > 4 else ibi_ms
    if len(ibi_trimmed) < 2:
        return None
    diffs = np.diff(ibi_trimmed)
    sdnn = float(np.std(ibi_trimmed))
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    pnn50 = float(100.0 * np.sum(np.abs(diffs) > 50) / max(len(diffs), 1))
    hr_bpm = float(60000.0 / np.mean(ibi_trimmed))
    return {"hr_bpm": hr_bpm, "sdnn_ms": sdnn, "rmssd_ms": rmssd,
            "pnn50_pct": pnn50, "n_intervals": len(ibi_trimmed)}


def _interp_crossing(x1, y1, x2, y2, level):
    """Linear-interpolated x where the segment (x1,y1)-(x2,y2) crosses `level`."""
    if y2 == y1:
        return x1
    frac = (level - y1) / (y2 - y1)
    return x1 + frac * (x2 - x1)


def extract_beat_morphology(ppg_filtered, fs, peaks, troughs):
    """
    Per-beat waveform features, using interior beats only (each beat
    needs a trough before AND after its peak - so the very first and
    last detected peak are skipped, same edge-trimming logic as HRV).
    Returns a list of per-beat feature dicts.
    """
    beats = []
    for j in range(1, len(peaks) - 1):
        onset = troughs[j - 1]
        peak = peaks[j]
        offset = troughs[j]
        if onset is None or offset is None or not (onset < peak < offset):
            continue

        cycle = ppg_filtered[onset:offset + 1]
        baseline = ppg_filtered[onset]
        amplitude = ppg_filtered[peak] - baseline
        if amplitude <= 0:
            continue

        rise_time_s = (peak - onset) / fs
        fall_time_s = (offset - peak) / fs

        half_level = baseline + amplitude / 2.0
        rise_cross = None
        for k in range(onset, peak):
            if ppg_filtered[k] <= half_level <= ppg_filtered[k + 1]:
                rise_cross = _interp_crossing(k, ppg_filtered[k], k + 1, ppg_filtered[k + 1], half_level)
                break
        fall_cross = None
        for k in range(peak, offset):
            if ppg_filtered[k] >= half_level >= ppg_filtered[k + 1]:
                fall_cross = _interp_crossing(k, ppg_filtered[k], k + 1, ppg_filtered[k + 1], half_level)
                break
        pulse_width_s = ((fall_cross - rise_cross) / fs) if (rise_cross is not None and fall_cross is not None) else None

        pulse_area = float(_trapz(cycle - baseline, dx=1.0 / fs))

        rise_seg = ppg_filtered[onset:peak + 1]
        fall_seg = ppg_filtered[peak:offset + 1]
        max_rise_slope = float(np.max(np.diff(rise_seg)) * fs) if len(rise_seg) > 1 else None
        max_fall_slope = float(np.min(np.diff(fall_seg)) * fs) if len(fall_seg) > 1 else None

        # Dicrotic notch: first local minimum in the falling segment
        # (strictly before the true foot at `offset`); the secondary/
        # reflected wave is the local max right after it.
        notch_frac, aix = None, None
        interior_fall = fall_seg[:-1]
        if len(interior_fall) > 4:
            local_min_idx, _ = sig.find_peaks(-interior_fall, prominence=amplitude * 0.03)
            if len(local_min_idx) > 0:
                notch_idx = int(local_min_idx[0])
                notch_val = interior_fall[notch_idx]
                notch_frac = notch_idx / max(len(fall_seg) - 1, 1)
                after = interior_fall[notch_idx:]
                if len(after) > 2:
                    sec_peak_val = float(np.max(after))
                    if amplitude > 0:
                        aix = (sec_peak_val - notch_val) / amplitude

        beats.append({
            "amplitude": float(amplitude),
            "rise_time_s": float(rise_time_s),
            "fall_time_s": float(fall_time_s),
            "pulse_width_s": pulse_width_s,
            "pulse_area": pulse_area,
            "max_rise_slope": max_rise_slope,
            "max_fall_slope": max_fall_slope,
            "notch_frac": notch_frac,
            "augmentation_index": aix,
        })
    return beats


def aggregate_morphology(beats):
    if not beats:
        return None

    def _mean(key):
        vals = [b[key] for b in beats if b.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    pw_mean = _mean("pulse_width_s")
    return {
        "amplitude": _mean("amplitude"),
        "rise_time_ms": (_mean("rise_time_s") or 0) * 1000.0,
        "fall_time_ms": (_mean("fall_time_s") or 0) * 1000.0,
        "pulse_width_ms": pw_mean * 1000.0 if pw_mean is not None else None,
        "pulse_area": _mean("pulse_area"),
        "max_rise_slope": _mean("max_rise_slope"),
        "max_fall_slope": _mean("max_fall_slope"),
        "notch_frac": _mean("notch_frac"),
        "augmentation_index": _mean("augmentation_index"),
        "n_beats_used": len(beats),
    }


def assess_signal_quality(ir_detrended, ppg_filtered, peaks, fs):
    """
    Simple, transparent signal-quality indicators:
      - snr_db: power of the filtered (in-band, pulsatile) signal vs.
        power of everything filtered OUT (out-of-band residual).
      - motion_artifact_pct: % of samples where the out-of-band
        residual is an outlier (>3 std from its own mean).
      - beat_quality_pct: % of beat-to-beat intervals within 25% of
        the median interval (flags physiologically implausible beats).
    """
    residual = ir_detrended - ppg_filtered
    sig_power = np.var(ppg_filtered)
    noise_power = np.var(residual)
    snr_db = 10.0 * np.log10(sig_power / noise_power) if noise_power > 1e-9 else None

    resid_mean, resid_std = np.mean(residual), np.std(residual)
    if resid_std > 1e-9:
        outliers = np.abs(residual - resid_mean) > 3 * resid_std
        motion_pct = 100.0 * np.sum(outliers) / len(residual)
    else:
        motion_pct = 0.0

    beat_quality_pct = None
    if len(peaks) >= 4:
        ibi = np.diff(peaks)
        median_ibi = np.median(ibi)
        if median_ibi > 0:
            good = np.abs(ibi - median_ibi) <= 0.25 * median_ibi
            beat_quality_pct = 100.0 * np.sum(good) / len(ibi)

    return {
        "snr_db": float(snr_db) if snr_db is not None else None,
        "motion_artifact_pct": float(motion_pct),
        "beat_quality_pct": beat_quality_pct,
    }


def estimate_spo2(ir_raw, red_raw):
    """
    Classic simplified ratio-of-ratios SpO2 estimate:
        R = (AC_red/DC_red) / (AC_ir/DC_ir)
        SpO2 = 110 - 25*R
    This is the textbook formula, NOT calibrated against a reference
    pulse oximeter - treat the output as illustrative only.
    """
    dc_ir, dc_red = np.mean(ir_raw), np.mean(red_raw)
    ac_ir = np.std(ir_raw)
    ac_red = np.std(red_raw)
    if dc_ir <= 0 or dc_red <= 0 or ac_ir <= 0:
        return None
    r_ratio = (ac_red / dc_red) / (ac_ir / dc_ir)
    spo2 = 110.0 - 25.0 * r_ratio
    return float(np.clip(spo2, 70.0, 100.0))


def compute_stiffness_index(hrv, morphology):
    """
    Combine augmentation index, dicrotic-notch timing, and HRV (SDNN)
    into one 0-100 heuristic 'Stiffness Proxy Index'. Uses genuine
    pulse-wave-analysis concepts (an earlier/larger reflected wave and
    lower SDNN both nudge the index up), but the weights/thresholds
    are a documented teaching heuristic, not a validated clinical score.
    """
    if hrv is None or morphology is None or morphology.get("augmentation_index") is None \
            or morphology.get("notch_frac") is None:
        return None

    aix = morphology["augmentation_index"]
    notch_frac = morphology["notch_frac"]
    sdnn = hrv["sdnn_ms"]

    aix_score = np.clip(aix / 0.5, 0, 1)
    # notch_frac here is measured as a fraction of the FALL segment
    # (peak -> foot), not the whole beat cycle. Thresholds below were
    # calibrated against the simulator's three demo profiles - see
    # project notes: elastic ~0.40, moderate ~0.33, stiff ~0.29.
    notch_score = np.clip((0.42 - notch_frac) / (0.42 - 0.27), 0, 1)
    sdnn_score = np.clip(1.0 - (sdnn / 100.0), 0, 1)

    index = 100.0 * (0.5 * aix_score + 0.3 * notch_score + 0.2 * sdnn_score)
    return float(np.clip(index, 0, 100))


def classify_index(index):
    if index is None:
        return "Undetermined"
    if index < 40:
        return "Low"
    elif index < 70:
        return "Moderate"
    return "High"


DOCTOR_COMMENTS = {
    "Low": ("Your pulse waveform shows a well-separated reflected wave and good "
            "beat-to-beat variability - consistent with good vascular elasticity "
            "for this quick screen."),
    "Moderate": ("Your pulse waveform shows a moderately early/prominent reflected "
                 "wave. This can happen for benign reasons (posture, sensor contact, "
                 "recent activity, caffeine) but is worth tracking over a few sessions."),
    "High": ("Your pulse waveform shows an early, prominent reflected wave and low "
             "beat-to-beat variability - as a rough proxy only, this leans toward "
             "reduced vascular elasticity. This is NOT a diagnosis; sensor placement, "
             "motion, and cold extremities can all produce this same pattern."),
    "Undetermined": ("I couldn't reliably detect enough clean heartbeats (or notch "
                      "structure) in this recording to comment on waveform shape. "
                      "Please try again, staying still with firm sensor contact."),
}

RED_FLAG_SYMPTOMS = [
    "chest pain", "chest tightness", "shortness of breath", "short of breath",
    "can't breathe", "cant breathe", "difficulty breathing", "dizzy",
    "dizziness", "faint", "fainted", "palpitation", "irregular heartbeat",
    "racing heart", "numbness", "severe headache", "blurred vision",
    "sweating a lot", "nausea",
]


def build_consult_suggestion(category, feeling_text):
    feeling_lower = (feeling_text or "").lower()
    flagged = [s for s in RED_FLAG_SYMPTOMS if s in feeling_lower]
    if flagged:
        return ("Because you mentioned " + ", ".join(flagged) + ", please consult a "
                "doctor soon regardless of what this screen shows - real symptoms "
                "always matter more than a DIY sensor reading.")
    if category == "Undetermined":
        return "No reliable reading yet - let's redo the capture before deciding anything."
    if category == "Low":
        return ("Based on this screen alone, there's no indication you need to see a "
                "doctor urgently. Periodic re-checks are still a good habit.")
    if category == "Moderate":
        return ("Not an emergency based on this screen, but it would be reasonable to "
                "mention this reading to a doctor at your next regular visit, "
                "especially if it shows up consistently across multiple sessions.")
    if category == "High":
        return ("This screen leans toward a pattern worth having checked properly - "
                "consider booking a routine appointment with a doctor for a proper "
                "vascular/cardiovascular check, even if you feel fine right now.")
    return "Please consult a doctor if you have any concerns."
