"""Measure surface artifacts that lossy codecs and generative pipelines leave behind.

Two scores come out of this module:

``score``
    Every artifact found, codec damage included. Says how "processed" a file
    looks overall.
``generator_score``
    Only the surface artifacts often linked to generative output (vocoder HF
    void, watermark tones, digital silence, duplicated channels, over-smoothed
    HF, machine-perfect event grid). The key name is kept for compatibility;
    the UI and README call it "artefak pola generatif (indikatif)".

Neither score says where the audio came from. Both are summaries of measurable
surface artifacts; they are not evidence of human or AI authorship and not an
AI-detector probability.

Codec findings are measured against a baseline: the same audio re-encoded at
the source's own codec and bitrate. A 192 kb/s MP3 stops at ~18 kHz whatever is
inside it, so that cutoff is reported only when the file is duller than the
codec that produced it would be by itself.

Everything is measured, nothing is guessed: every finding carries the number
that produced it so you can argue with the threshold.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from . import audio, dsp, loudness

N_FFT = 4096
HOP = 1024
ANALYSIS_CAP_S = 240.0
SILENCE_DBFS = -80.0

# (low_hz, high_hz) -> per-frame energy series, used for dynamics / tracking
BAND_EDGES = [
    (60, 1000),
    (1000, 4000),
    (4000, 8000),
    (8000, 12000),
    (12000, 16000),
    (16000, 20000),
]
BAND_NAMES = ["low", "mid", "himid", "presence", "air", "top"]

# How much the midband level must move before HF tracking means anything.
# Below this the "difference" is only measurement noise: a steady signal (white
# noise, a held drone, a flat tone) has no dynamics for the HF band to follow,
# so a flat HF band is not evidence that it was pasted on.
MID_VARIATION_MIN_DB = 3.0


# --------------------------------------------------------------------------- #
# spectral passes
# --------------------------------------------------------------------------- #
def _frame_bands(mono: np.ndarray, sr: int, n_fft: int = N_FFT, hop: int = HOP):
    """Stream the STFT and return the long-term spectrum plus per-frame bands."""
    win = dsp.window(n_fft)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    frames = 1 + (mono.size - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BAND_EDGES]
    # calibrate so that an on-bin sine of amplitude A peaks at A**2: this makes
    # every dB number below an honest dBFS reading instead of an arbitrary one
    scale = 4.0 / (win.sum() ** 2)
    sum_power = np.zeros(freqs.size)
    total_db = np.empty(frames)
    band_db = np.empty((frames, len(masks)))

    step = 512
    for start in range(0, frames, step):
        end = min(frames, start + step)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(start, end)[:, None]
        S = np.fft.rfft(mono[idx] * win, axis=1)
        P = (S.real ** 2 + S.imag ** 2) * scale
        sum_power += P.sum(axis=0)
        total_db[start:end] = dsp.to_db(P.sum(axis=1))
        for b, mask in enumerate(masks):
            band_db[start:end, b] = dsp.to_db(P[:, mask].sum(axis=1))
    return sum_power / frames, freqs, total_db, band_db


def _frames_spectrum(mono: np.ndarray, sr: int, which: np.ndarray,
                     n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    """Mean power spectrum over a chosen set of frame indices."""
    win = dsp.window(n_fft)
    which = np.asarray(which, dtype=np.int64)
    if which.size == 0:
        return np.zeros(n_fft // 2 + 1)
    need = int(which.max()) * hop + n_fft
    if mono.size < need:
        mono = np.pad(mono, (0, need - mono.size))
    acc = np.zeros(n_fft // 2 + 1)
    scale = 4.0 / (win.sum() ** 2)
    step = 256
    for start in range(0, which.size, step):
        sel = which[start:start + step]
        idx = np.arange(n_fft)[None, :] + hop * sel[:, None]
        S = np.fft.rfft(mono[idx] * win, axis=1)
        acc += ((S.real ** 2 + S.imag ** 2) * scale).sum(axis=0)
    return acc / which.size


def _bin_series(mono: np.ndarray, sr: int, bins: list[int],
                n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    """Per-frame level (dB) of a handful of bins, shape (frames, len(bins))."""
    win = dsp.window(n_fft)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    frames = 1 + (mono.size - n_fft) // hop
    out = np.empty((frames, len(bins)))
    step = 512
    for start in range(0, frames, step):
        end = min(frames, start + step)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(start, end)[:, None]
        S = np.fft.rfft(mono[idx] * win, axis=1)
        P = S.real ** 2 + S.imag ** 2
        for j, b in enumerate(bins):
            lo, hi = max(0, b - 1), min(P.shape[1], b + 2)
            out[start:end, j] = dsp.to_db(P[:, lo:hi].sum(axis=1))
    return out


# --------------------------------------------------------------------------- #
# individual tests
# --------------------------------------------------------------------------- #
def _find_tones(mono: np.ndarray, sr: int, mean_power: np.ndarray,
                freqs: np.ndarray, bandwidth: float) -> list[dict]:
    """Narrow, stationary peaks that survive silence -> watermark candidates.

    Ordinary musical harmonics fail the last test: they vanish in quiet frames,
    an embedded marker does not.
    """
    bin_hz = float(freqs[1] - freqs[0])
    # Raw bins, not a smoothed envelope: averaging in dB smears a one-bin tone
    # by 10*log10(window) and hides exactly what we are looking for.
    raw = dsp.to_db(mean_power, floor=-140.0)
    base = median_filter(raw, size=int(max(9, round(1800 / bin_hz))) | 1, mode="nearest")
    resid = raw - base

    upper = min(bandwidth * 0.95, sr * 0.45)
    candidates = np.where((resid > 12.0) & (freqs > 250) & (freqs < upper))[0]
    if candidates.size == 0:
        return []

    groups = np.split(candidates, np.where(np.diff(candidates) > 2)[0] + 1)
    groups = sorted(groups, key=lambda g: -float(np.max(resid[g])))
    picks = [int(g[np.argmax(resid[g])]) for g in groups[:8]]
    series = _bin_series(mono, sr, picks)

    tones = []
    for j, b in enumerate(picks):
        level = series[:, j]
        med = float(np.median(level))
        quiet_cut = float(np.percentile(level, 15))
        quiet = level <= quiet_cut
        presence = float(np.mean(level > med - 9.0))
        quiet_level = float(np.median(level[quiet])) if quiet.any() else med
        drift = float(np.std(level[level > med - 9.0])) if presence > 0 else 99.0
        # a marker is steady and keeps its level when the music stops; a
        # harmonic drifts with the instrument and disappears with it
        if presence < 0.65 or (med - quiet_level) > 10.0 or drift > 3.0:
            continue
        tones.append(
            {
                "freq_hz": round(float(freqs[b]), 1),
                "excess_db": round(float(resid[b]), 2),
                "presence": round(presence, 3),
                "level_drift_db": round(drift, 2),
            }
        )
    return tones


def _silence(xs: np.ndarray, sr: int, edge_guard_s: float = 0.5) -> tuple[float, int]:
    """Digital silence, ignoring the priming/padding every lossy encoder adds."""
    amp = np.max(np.abs(xs), axis=1)
    silent = amp < 10.0 ** (SILENCE_DBFS / 20.0)
    guard = int(edge_guard_s * sr)
    if silent.size > 2 * guard + 1:
        silent = silent[guard:-guard]
    ratio = float(silent.mean())
    runs = 0
    if silent.any():
        padded = np.concatenate(([0], silent.astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(padded))
        runs = int(np.sum((edges[1::2] - edges[0::2]) >= 32))
    return ratio, runs


def onset_times(mono: np.ndarray, sr: int, rel: float = 0.30) -> np.ndarray:
    """Onset positions in seconds, at 1 ms resolution.

    Uses the smoothed envelope follower (not the raw signal - a 1 ms frame rate
    on raw amplitude finds tens of thousands of meaningless peaks) but sampled
    at 1 ms, because a 5 ms grid cannot see the 3 ms humanisation that
    separates a machine grid from a played one.
    """
    # sharp follower (5 ms attack / 30 ms release): the default 15/140 ms
    # envelope smears a transient over ~40 ms and hides micro-timing.
    env = dsp.envelope(np.asarray(mono, dtype=np.float64), sr,
                       attack_ms=5.0, release_ms=30.0)  # 0..1, normalised
    step = max(1, sr // 1000)
    usable = (env.size // step) * step
    if usable < step * 50:
        return np.empty(0)
    e = env[:usable].reshape(-1, step).max(axis=1)
    d = np.diff(e)
    idx = np.where((d[:-1] > 0) & (d[1:] <= 0) & (e[1:-1] > rel))[0] + 1
    return idx.astype(np.float64) / 1000.0


def _onsets(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Return (onset rate per minute, IOI coefficient of variation, grid lock)."""
    times = onset_times(mono, sr)
    if times.size < 12:
        return 0.0, 0.0, 0.0
    ioi = np.diff(times)
    ioi = ioi[(ioi > 0.06) & (ioi < 4.0)]
    if ioi.size < 8:
        return 0.0, 0.0, 0.0
    med = float(np.median(ioi))
    cv = float(np.std(ioi) / (np.mean(ioi) + 1e-9))
    # musically meaningful quantisation window: 2% of the beat (min 4 ms).
    # A machine grid keeps every interval inside it, a played performance does not.
    tol = max(0.004, 0.02 * med)
    lock = float(np.mean(np.abs(ioi - med) <= tol))
    span = float(times[-1] - times[0])
    rate = (times.size - 1) / (span / 60.0) if span > 0 else 0.0
    return float(rate), cv, lock


# --------------------------------------------------------------------------- #
# codec baseline
# --------------------------------------------------------------------------- #
# A lossy encoder drops everything above a cutoff it picks from the bitrate.
# That cutoff belongs to the container, not to the music, so it is only an
# artifact when the file is duller than the same encoder would be.
BITRATE_LADDER = (96, 112, 128, 160, 192, 224, 256, 320)
LOSSY_EXTS = (("mp3", ".mp3"), ("aac", ".m4a"), ("vorbis", ".ogg"))
# A deficit up to this far below the reference is natural top-end rolloff, not
# a lowpass artifact. Above it, severity grows over LOWPASS_SCALE_HZ.
LOWPASS_FREE_HZ = 3000.0
LOWPASS_SCALE_HZ = 4000.0
LOSSLESS_REFERENCE_HZ = 20000.0


def _spectral_edge(mono: np.ndarray, sr: int, n_fft: int = N_FFT,
                   hop: int = HOP) -> dict:
    """Bandwidth, cutoff slope, HF void and shelf from the loudest frames.

    One function for both the file and its baseline, so the two numbers are
    measured identically; comparing them any other way would be meaningless.
    """
    mean_power, freqs, total_db, band_db = _frame_bands(mono, sr, n_fft, hop)
    bin_hz = float(freqs[1] - freqs[0])
    # Bandwidth has to be measured where there is signal. On sparse material a
    # long-term average is dominated by decays and silence, which lifts the
    # apparent floor above the cutoff and hides the brickwall entirely.
    active_cut = float(np.percentile(total_db, 55))
    active_idx = np.where(total_db >= active_cut)[0]
    if active_idx.size < 8:
        active_idx = np.arange(total_db.size)
    active_power = _frames_spectrum(mono, sr, active_idx, n_fft, hop)
    sm = dsp.smooth_db(dsp.to_db(active_power, floor=-140.0),
                       int(max(9, round(300 / bin_hz))) | 1)

    mid_sel = (freqs >= 1000) & (freqs <= 6000)
    ref_db = float(np.percentile(sm[mid_sel], 90)) if mid_sel.any() else -60.0
    thr = ref_db - 45.0
    above = sm > thr
    hi_idx = 0
    for i in range(len(sm) - 1, 2, -1):
        if above[i] and above[i - 1] and above[i - 2]:
            hi_idx = i
            break
    effective_bw = float(freqs[hi_idx]) if hi_idx else 0.0

    k = max(1, int(round(500 / bin_hz)))
    tail = sm[min(len(sm), hi_idx + 2 * k): min(len(sm), hi_idx + 8 * k)]
    hf_void_db = float(ref_db - np.mean(tail)) if tail.size else 0.0

    lo_i, hi_i = max(0, hi_idx - 2 * k), min(len(sm) - 1, hi_idx + 2 * k)
    cliff = 0.0
    if hi_i > lo_i:
        df = (freqs[hi_i] - freqs[lo_i]) / 1000.0
        cliff = float((sm[hi_i] - sm[lo_i]) / df) if df > 0 else 0.0

    shelf_hi = sm[(freqs >= 10000) & (freqs <= min(14000.0, max(effective_bw * 0.98, 1000.0)))]
    shelf_lo = sm[(freqs >= 2000) & (freqs <= 4000)]
    hf_shelf_db = float(np.mean(shelf_hi) - np.mean(shelf_lo)) if shelf_hi.size and shelf_lo.size else -99.0

    return {
        "freqs": freqs,
        "mean_power": mean_power,
        "active_power": active_power,
        "total_db": total_db,
        "band_db": band_db,
        "ref_db": ref_db,
        "effective_bandwidth_hz": effective_bw,
        "cliff_db_per_khz": cliff,
        "hf_void_db": hf_void_db,
        "hf_shelf_db": hf_shelf_db,
    }


def _lossy_ext(info: audio.MediaInfo | None) -> str | None:
    if info is None:
        return None
    codec = (info.codec or "").lower()
    for key, ext in LOSSY_EXTS:
        if key in codec:
            return ext
    return None


def _codec_baseline(sr: int, info: audio.MediaInfo | None) -> dict | None:
    """Measure the cutoff this codec+bitrate produces by itself.

    The reference is broadband noise, not the file's own audio: re-encoding the
    file would reproduce whatever band-limiting the file already carries, so a
    source brickwalled at 15 kHz and then encoded at 320 kb/s would look normal.
    Noise has energy everywhere, so what disappears from it is the codec's
    doing alone. Returns None for lossless sources, where no cutoff is expected
    and the absolute thresholds still apply.
    """
    ext = _lossy_ext(info)
    bitrate = float(info.bitrate_kbps or 0.0) if info else 0.0
    if ext is None or bitrate <= 0 or sr <= 0:
        return None
    kbps = min(BITRATE_LADDER, key=lambda b: abs(b - bitrate))
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((int(10.0 * sr), 2))
    ref /= max(1.0, float(np.max(np.abs(ref)))) * 1.2
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "baseline" + ext)
            audio.save(path, ref, sr, bitrate=f"{kbps}k")
            y, ysr, _ = audio.load(path)
    except Exception:
        return None
    edge = _spectral_edge(np.asarray(y, dtype=np.float64).mean(axis=1), ysr)
    return {
        "codec": info.codec,
        "bitrate_kbps": kbps,
        "reference": "broadband-noise",
        "effective_bandwidth_hz": round(edge["effective_bandwidth_hz"], 1),
        "hf_void_db": round(edge["hf_void_db"], 1),
        "hf_shelf_db": round(edge["hf_shelf_db"], 1),
    }


def lowpass_reference_hz(sr: int, baseline: dict | None) -> float:
    """Bandwidth a clean file is expected to reach.

    Lossy files are compared with the cutoff the same codec+bitrate produces
    by itself; lossless files with min(sr/2, 20 kHz). A deficit up to
    ``LOWPASS_FREE_HZ`` below this reference is treated as natural top-end
    rolloff, not as a lowpass artifact.
    """
    if baseline is not None:
        return float(baseline["effective_bandwidth_hz"])
    return min(float(sr) / 2.0, LOSSLESS_REFERENCE_HZ)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _score(findings: list[dict], origin: str | None = None) -> float:
    total = 0.0
    for f in findings:
        if origin is not None and f["origin"] != origin:
            continue
        total += f["severity"] * f["weight"]
    return round(100.0 * (1.0 - np.exp(-total / 2.2)), 1)


def _verdict(score: float) -> str:
    if score < 20:
        return "bersih"
    if score < 45:
        return "ringan"
    if score < 70:
        return "sedang"
    return "kuat"


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def analyze(x: np.ndarray, sr: int, info: audio.MediaInfo | None = None,
            cap_s: float = ANALYSIS_CAP_S) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] > 2:
        x = x.mean(axis=1, keepdims=True)
    n_ch = x.shape[1]

    full_peak = float(np.max(np.abs(x))) if x.size else 0.0
    cap = int(min(x.shape[0], max(1.0, cap_s) * sr))
    xs = x[:cap]
    mono = xs.mean(axis=1)

    edge = _spectral_edge(mono, sr)
    freqs = edge["freqs"]
    mean_power = edge["mean_power"]
    active_power = edge["active_power"]
    total_db = edge["total_db"]
    band_db = edge["band_db"]
    ref_db = edge["ref_db"]
    effective_bw = edge["effective_bandwidth_hz"]
    hf_void_db = edge["hf_void_db"]
    cliff = edge["cliff_db_per_khz"]
    hf_shelf_db = edge["hf_shelf_db"]

    # --- noise floor from the quietest frames ------------------------------- #
    # "quietest" means within 3 dB of the actual minimum: an arbitrary
    # percentile picks ordinary music on sparse tracks and reports the mix as
    # the noise floor. Encoder priming/padding is left out, otherwise a file
    # that merely starts with a zeroed block reads as a dead floor.
    guard = int(0.5 * sr)
    frame_t = np.arange(total_db.size) * HOP
    interior = (frame_t >= guard) & (frame_t + N_FFT <= len(xs) - guard)
    cand = np.where(interior)[0]
    if cand.size < 8:
        cand = np.arange(total_db.size)
    quiet_idx = cand[total_db[cand] <= float(np.min(total_db[cand])) + 3.0]
    if quiet_idx.size > max(64, cand.size // 4):
        quiet_idx = quiet_idx[:: max(1, quiet_idx.size // (cand.size // 4))]
    noise_p = _frames_spectrum(mono, sr, quiet_idx)
    nband = (freqs >= 400) & (freqs <= 8000)
    np_band = np.maximum(noise_p[nband], 1e-20)
    noise_floor_dbfs = float(dsp.to_db(np_band.mean()))
    noise_flatness = float(np.exp(np.mean(np.log(np_band))) / np.mean(np_band))

    # --- sample-level tests -------------------------------------------------- #
    silence_ratio, silence_runs = _silence(xs, sr)
    amp = np.max(np.abs(xs), axis=1)
    clip_ratio = float(np.mean(amp >= 0.999)) if amp.size else 0.0
    dc = float(np.max(np.abs(xs.mean(axis=0)))) if xs.size else 0.0
    peak_dbfs = 20.0 * np.log10(full_peak) if full_peak > 0 else -200.0
    rms = float(np.sqrt(np.mean(xs ** 2))) if xs.size else 0.0
    rms_dbfs = 20.0 * np.log10(rms) if rms > 0 else -200.0

    corr, width_db = None, None
    if n_ch == 2 and xs.shape[0] > 256:
        L, R = xs[:, 0], xs[:, 1]
        if L.std() > 1e-9 and R.std() > 1e-9:
            corr = float(np.corrcoef(L, R)[0, 1])
        mid_s = 0.5 * (L + R)
        side_s = 0.5 * (L - R)
        if np.mean(mid_s ** 2) > 1e-12:
            width_db = float(10 * np.log10(max(np.mean(side_s ** 2), 1e-20)
                                           / np.mean(mid_s ** 2)))

    # --- high band behaviour ------------------------------------------------- #
    hf_dyn_db = None
    hf_track_db = None
    hf_dyn_ratio = None
    mid_std = None
    if effective_bw > 16500 and band_db.shape[0] > 32:
        mid_lvl = band_db[:, 1]
        air_lvl = band_db[:, 4]
        active = mid_lvl > np.percentile(mid_lvl, 40)
        has_air = active.sum() > 32 and float(np.median(air_lvl[active])) > -75.0
        if has_air:
            hf_dyn_db = float(np.std(air_lvl[active]))
            hf_track_db = float(np.std(air_lvl[active] - mid_lvl[active]))
            mid_std = float(np.std(mid_lvl[active]))
            if mid_std > 0.5:
                hf_dyn_ratio = hf_dyn_db / mid_std

    onset_pm, onset_cv, grid_lock = _onsets(mono, sr)
    tones = _find_tones(mono, sr, mean_power, freqs, effective_bw)
    loud = loudness.measure(x, sr)
    baseline = _codec_baseline(sr, info)
    expected_bw = baseline["effective_bandwidth_hz"] if baseline else None
    expected_void = baseline["hf_void_db"] if baseline else None

    metrics = {
        "duration_s": round(x.shape[0] / sr, 3),
        "sample_rate": int(sr),
        "channels": int(n_ch),
        "peak_dbfs": round(float(peak_dbfs), 2),
        "true_peak_dbtp": loud["true_peak_dbtp"],
        "lufs_i": loud["lufs_i"],
        "rms_dbfs": round(float(rms_dbfs), 2),
        "crest_db": round(float(peak_dbfs - rms_dbfs), 2),
        "clip_ratio": round(clip_ratio, 6),
        "dc_offset": round(dc, 6),
        "effective_bandwidth_hz": round(effective_bw, 1),
        "codec_expected_bandwidth_hz": (round(expected_bw, 1)
                                        if expected_bw is not None else None),
        "cliff_db_per_khz": round(cliff, 1),
        "hf_void_db": round(hf_void_db, 1),
        "hf_shelf_db": round(hf_shelf_db, 1),
        "noise_floor_dbfs": round(noise_floor_dbfs, 1),
        "noise_flatness": round(noise_flatness, 4),
        "digital_silence_ratio": round(silence_ratio, 5),
        "silence_runs": silence_runs,
        "stereo_correlation": round(corr, 4) if corr is not None else None,
        "stereo_width_db": round(width_db, 2) if width_db is not None else None,
        "hf_dynamics_db": round(hf_dyn_db, 2) if hf_dyn_db is not None else None,
        "hf_tracking_db": round(hf_track_db, 2) if hf_track_db is not None else None,
        "hf_dynamics_ratio": round(hf_dyn_ratio, 3) if hf_dyn_ratio is not None else None,
        "onset_rate_per_min": round(onset_pm, 1),
        "onset_cv": round(onset_cv, 3),
        "grid_lock": round(grid_lock, 3),
        "watermark_tones": tones,
    }

    # --- findings ------------------------------------------------------------ #
    findings: list[dict] = []

    def add(fid: str, origin: str, severity: float, weight: float,
            label: str, detail: str) -> None:
        sev = float(np.clip(severity, 0.0, 1.0))
        if sev <= 0.03:
            return
        findings.append(
            {
                "id": fid,
                "origin": origin,
                "severity": round(sev, 3),
                "weight": weight,
                "label": label,
                "detail": detail,
            }
        )

    reference_bw = lowpass_reference_hz(sr, baseline)
    deficit = reference_bw - effective_bw
    lowpass_severity = (deficit - LOWPASS_FREE_HZ) / LOWPASS_SCALE_HZ
    if effective_bw > 0 and lowpass_severity > 0:
        if expected_bw is None:
            lowpass_label = "Brickwall lowpass"
            lowpass_detail = (
                f"Spektrum berhenti di {effective_bw/1000:.1f} kHz "
                f"(turun {abs(cliff):.0f} dB/kHz), {deficit:.0f} Hz di bawah acuan "
                f"{reference_bw/1000:.1f} kHz untuk sumber {sr/1000:.1f} kHz; defisit "
                f"sampai {LOWPASS_FREE_HZ/1000:.0f} kHz dianggap rolloff alami. Ciri "
                f"encoder lossy / sumber ber-sample-rate rendah, bukan ciri generator.")
        else:
            # Only the part below what this codec does by itself is an artifact.
            lowpass_label = "Cutoff di bawah baseline codec"
            lowpass_detail = (
                f"Spektrum berhenti di {effective_bw/1000:.1f} kHz, {deficit:.0f} Hz "
                f"di bawah {expected_bw/1000:.1f} kHz yang dihasilkan codec "
                f"{baseline['bitrate_kbps']} kb/s yang sama; defisit sampai "
                f"{LOWPASS_FREE_HZ/1000:.0f} kHz dianggap rolloff alami, di atas itu "
                f"dihitung artefak.")
        add("lowpass", "codec", lowpass_severity, 1.0, lowpass_label, lowpass_detail)
    if hf_void_db > 30:
        if expected_void is None:
            add("hf_void", "codec", (hf_void_db - 30) / 60.0, 0.6,
                "Lubang HF",
                f"Di atas {effective_bw/1000:.1f} kHz sisa energinya {hf_void_db:.0f} dB "
                f"di bawah midband: tidak ada 'air' sama sekali.")
        else:
            excess = hf_void_db - expected_void
            add("hf_void", "codec", (excess - 12.0) / 40.0, 0.6,
                "Lubang HF lebih dalam dari codec",
                f"Di atas {effective_bw/1000:.1f} kHz sisa energinya {hf_void_db:.0f} dB, "
                f"{excess:.0f} dB lebih dalam daripada baseline "
                f"{baseline['bitrate_kbps']} kb/s yang dipotong dengan cara sama.")
    if hf_shelf_db < -25 and effective_bw > 15000:
        add("dull_top", "codec", (-hf_shelf_db - 25) / 25.0, 0.8,
            "Top end tumpul",
            f"Rata-rata 10-14 kHz {abs(hf_shelf_db):.0f} dB di bawah 2-4 kHz.")

    if tones:
        worst = max(t["excess_db"] for t in tones)
        add("watermark", "generator", 0.4 + min(0.6, worst / 30.0), 2.5,
            "Nada watermark",
            f"{len(tones)} puncak narrow yang tetap ada di frame sepi: "
            + ", ".join(f"{t['freq_hz']:.0f} Hz (+{t['excess_db']:.0f} dB)" for t in tones[:5]))

    if silence_ratio > 0.005:
        add("digital_silence", "generator", min(1.0, silence_ratio / 0.05), 1.5,
            "Senyap digital",
            f"{silence_ratio*100:.2f}% sample di bawah {SILENCE_DBFS:.0f} dBFS "
            f"dalam {silence_runs} blok: tidak ada room tone, khas render offline.")

    if corr is not None and corr > 0.995:
        add("mono_dup", "generator", (corr - 0.995) / 0.005, 2.0,
            "Kanal L/R identik",
            f"Korelasi stereo {corr:.4f}: kedua kanal hampir sama persis "
            f"(width {width_db:.1f} dB), khas output model mono yang di-duplikasi.")

    if hf_dyn_ratio is not None and hf_dyn_ratio < 0.45:
        add("hf_smooth", "generator", (0.45 - hf_dyn_ratio) / 0.35, 1.8,
            "HF terlalu halus",
            f"Dinamika 12-16 kHz hanya {hf_dyn_ratio*100:.0f}% dari dinamika "
            f"midband ({hf_dyn_db:.1f} dB vs {np.std(band_db[:, 1]):.1f} dB): "
            f"vocoder meredam tekstur HF.")

    # A tracking test needs something to track. A steady midband (white noise,
    # a held drone) makes a steady HF band the expected result, not an artifact.
    if (hf_track_db is not None and hf_track_db < 2.5
            and mid_std is not None and mid_std >= MID_VARIATION_MIN_DB):
        add("hf_decoupled", "generator", (2.5 - hf_track_db) / 2.5, 1.4,
            "HF tidak mengikuti midband",
            f"Selisih level HF-mid hanya bervariasi {hf_track_db:.1f} dB "
            f"sementara midband bervariasi {mid_std:.1f} dB: "
            f"HF tampak ditempel, bukan bagian dari sinyal.")

    if onset_cv and onset_cv < 0.012 and onset_pm > 30:
        add("machine_grid", "generator", (0.012 - onset_cv) / 0.012 * 0.8, 1.2,
            "Grid event mesin",
            f"{onset_pm:.0f} onset/menit dengan CV jarak {onset_cv:.3f} "
            f"({grid_lock*100:.0f}% di dalam 2% beat): jarak antar-hit hampir "
            f"identik, khas sequencer/render, bukan permainan manusia.")

    if noise_floor_dbfs < -85:
        add("dead_floor", "generator", (-85 - noise_floor_dbfs) / 20.0, 1.2,
            "Noise floor mati",
            f"Frame tersepi masih {noise_floor_dbfs:.0f} dBFS "
            f"(flatness {noise_flatness:.3f}): hampir tidak ada noise alami.")

    if clip_ratio > 0.00005 or peak_dbfs > -0.05:
        add("clipping", "mastering",
            min(0.95, 0.55 * max(0.0, (peak_dbfs + 1.0) / 2.0)
                + min(0.45, clip_ratio * 50.0)), 0.6,
            "Clipping / tanpa headroom",
            f"Peak {peak_dbfs:+.2f} dBFS, {clip_ratio*100:.3f}% sample mentok.")
    if dc > 1e-3:
        add("dc_offset", "mastering", min(1.0, abs(dc) * 50), 0.4,
            "DC offset", f"Rata-rata sample {dc:+.4f}.")

    tags = (info.tags if info else {}) or {}
    blob = " ".join(f"{k}={v}" for k, v in tags.items()).lower()
    markers = [mk for mk in ("suno", "udio", "elevenlabs", "resemble", "descript",
                             "murf", "tts", "text-to-speech", "stable audio",
                             "musicgen", "bark", "xtts", "diffrhythm", "c2pa",
                             "generated by")
               if mk in blob]
    if markers:
        add("metadata", "generator", 0.75, 1.2, "Metadata generator",
            "Tag kontainer menyebut " + ", ".join(markers) + ": "
            + ", ".join(f"{k}={v}" for k, v in list(tags.items())[:4]))

    findings.sort(key=lambda f: -(f["severity"] * f["weight"]))
    score = _score(findings)
    gen = _score(findings, "generator")

    result: dict[str, Any] = {
        "file": info.path if info else None,
        "media": info.to_dict() if info else None,
        "metrics": metrics,
        "codec_baseline": baseline,
        "findings": findings,
        "score": score,
        "generator_score": gen,
        "verdict": _verdict(score),
        "generator_verdict": _verdict(gen),
    }

    if info is not None:
        result["file"] = info.path
    # kept out of JSON output by cli/report; needed by the repair chain
    result["_spectrum"] = {"freqs": freqs, "power": active_power,
                           "mean_power": mean_power, "ref_db": ref_db}
    return result


def analyze_file(path: str, cap_s: float = ANALYSIS_CAP_S) -> dict[str, Any]:
    x, sr, info = audio.load(path)
    return analyze(x, sr, info, cap_s=cap_s)
