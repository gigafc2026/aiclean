"""Objective quality bookkeeping for the repair chain.

The chain must not only move artifact numbers, it must leave the music closer
to what was recorded. This module measures the things that matter for that
claim and gives the chain a hard budget:

* 1/3-octave band levels over the audible band, so a stage that tilts the
  tonal balance is caught even when RMS and loudness look fine;
* the largest band move and the energy-weighted band move (bands more than
  35 dB below the loudest are left out: only noise-floor residue lives there);
* RMS, LUFS and stereo correlation drift;
* effective bandwidth, so no stage may silently cut the top end.

``gate`` compares two measurements and returns the reasons a stage broke its
budget. The chain reverts such a stage instead of shipping it. ``compare``
proves the finished file against the source: a repair that widens the distance
in the audible band is reported, not hidden.

Everything is deterministic: Welch with a fixed segment size, no random seed.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import loudness

BAND_LO_HZ = 100.0
BAND_HI_HZ = 18000.0
FLOOR_REL_DB = 35.0
NPERSEG = 8192

# A single stage may not move a band by more than this. A real musical change
# (a filter, a shape) would show up here; phase-only or level-only stages stay
# far below it.
MAX_BAND_DB = 0.8
MAX_WEIGHTED_BAND_DB = 0.25
MAX_RMS_DB = 3.0
MAX_LUFS = 3.0
MAX_CORR = 0.08
MAX_BW_DROP_HZ = 900.0
# Bandwidth is read where the spectrum is 55 dB below the 1-6 kHz reference:
# at a brickwall the -45 dB point sits on the shoulder and moves by kilohertz
# between otherwise identical takes, while 55 dB reaches into the floor.
BW_DROP_DB = 55.0


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def band_levels(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """1/3-octave band centres and power in dB for the audible band."""
    mono = _mono(x)
    nper = int(min(NPERSEG, max(256, 2 ** int(np.floor(np.log2(max(256, mono.size)))))))
    f, p = signal.welch(mono, fs=sr, nperseg=nper)
    upper = min(BAND_HI_HZ, sr * 0.45)
    centres: list[float] = []
    power: list[float] = []
    fc = BAND_LO_HZ
    while fc <= upper:
        band_hi = min(fc * 2.0 ** (1.0 / 6.0), upper)
        sel = (f >= fc * 2.0 ** (-1.0 / 6.0)) & (f < band_hi)
        if sel.sum():
            centres.append(min(fc, upper))
            power.append(float(np.mean(p[sel])))
        fc *= 2.0 ** (1.0 / 3.0)
    return np.asarray(centres), 10.0 * np.log10(np.maximum(np.asarray(power), 1e-30))


def bandwidth_hz(x: np.ndarray, sr: int) -> float:
    """Highest band still within 55 dB of the 1-6 kHz reference.

    The curve is smoothed over 300 Hz first: right at a brickwall the crossing
    moves by whole kilohertz between two otherwise identical takes, and an
    unsmoothed reading would make the quality gate fire on measurement noise.
    """
    mono = _mono(x)
    nper = int(min(NPERSEG, max(256, 2 ** int(np.floor(np.log2(max(256, mono.size)))))))
    f, p = signal.welch(mono, fs=sr, nperseg=nper)
    db = 10.0 * np.log10(np.maximum(p, 1e-30))
    bin_hz = max(1e-9, float(f[1] - f[0]))
    db = uniform_filter1d(db, max(3, int(round(300.0 / bin_hz))) | 1, mode="nearest")
    ref_sel = (f >= 1000) & (f <= 6000)
    if not ref_sel.any():
        return 0.0
    thr = float(np.percentile(db[ref_sel], 90)) - BW_DROP_DB
    usable = min(len(db) - 1, int(np.searchsorted(f, min(BAND_HI_HZ, sr * 0.45))))
    above = db > thr
    for i in range(usable, 2, -1):
        if above[i] and above[i - 1] and above[i - 2]:
            return float(f[i])
    return 0.0


def measure(x: np.ndarray, sr: int, max_s: float | None = None) -> dict:
    """Measure a take.

    ``max_s`` samples a window instead of the whole file: on long files the
    quality gate does not need every second, and a 30 s window from 10% in
    avoids the intro and outro. The final source-vs-output proof still measures
    everything.
    """
    x = np.asarray(x, dtype=np.float64)
    if max_s and max_s > 0 and x.shape[0] > int(max_s * sr):
        start = min(x.shape[0] - 1, int(0.10 * x.shape[0]))
        x = x[start:start + int(max_s * sr)]
    mono = _mono(x)
    centres, levels = band_levels(x, sr)
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
    corr = None
    if x.ndim > 1 and x.shape[1] == 2 and mono.size > 256:
        l, r = x[:, 0], x[:, 1]
        if l.std() > 1e-9 and r.std() > 1e-9:
            corr = float(np.corrcoef(l, r)[0, 1])
    lufs = loudness.measure(x, sr)["lufs_i"]
    return {
        "centres": centres,
        "levels": levels,
        "rms_db": 20.0 * np.log10(max(rms, 1e-12)),
        "lufs": -70.0 if lufs is None else float(lufs),
        "corr": corr,
        "bandwidth": bandwidth_hz(x, sr),
    }


def band_delta(before: dict, after: dict) -> tuple[float, float]:
    """Largest and weighted band move over bands carrying signal.

    A stage is allowed to change the overall level (stereo rebuild, dynamic
    expansion); the comparison is matched to the RMS change first, so a uniform
    gain does not read as a tonal move.
    """
    if before["levels"].size == 0:
        return 0.0, 0.0
    n = min(before["levels"].size, after["levels"].size)
    l0, l1 = before["levels"][:n], after["levels"][:n]
    l1 = l1 - (after["rms_db"] - before["rms_db"])
    keep = l0 >= float(np.max(l0)) - FLOOR_REL_DB
    d = np.abs(l1[keep] - l0[keep])
    if d.size == 0:
        return 0.0, 0.0
    # loud bands matter more than quiet ones: weight by their linear level
    w = 10.0 ** (l0[keep] / 20.0)
    weighted = float(np.sum(d * w) / np.sum(w))
    return float(np.max(d)), weighted


def gate(before: dict, after: dict, *, allow_corr: bool = True,
         check_bands: bool = True, rms_budget: float = MAX_RMS_DB,
         band_budget: float = MAX_BAND_DB,
         weighted_budget: float = MAX_WEIGHTED_BAND_DB) -> list[str]:
    """Reasons the stage broke the quality budget (empty list = keep it)."""
    reasons: list[str] = []
    if before["bandwidth"] > 0 and after["bandwidth"] < before["bandwidth"] - MAX_BW_DROP_HZ:
        reasons.append(
            f"bandwidth turun {before['bandwidth']:.0f}→{after['bandwidth']:.0f} Hz")
    if check_bands:
        peak, weighted = band_delta(before, after)
        if peak > band_budget:
            reasons.append(f"keseimbangan tonal bergeser {peak:.2f} dB (batas {band_budget})")
        if weighted > weighted_budget:
            reasons.append(f"deviasi band berbobot {weighted:.2f} dB "
                           f"(batas {weighted_budget})")
    rms_shift = abs(after["rms_db"] - before["rms_db"])
    if rms_shift > rms_budget:
        reasons.append(f"RMS bergeser {rms_shift:.2f} dB (batas {rms_budget})")
    lufs_shift = abs(after["lufs"] - before["lufs"])
    if lufs_shift > MAX_LUFS:
        reasons.append(f"loudness bergeser {lufs_shift:.2f} LU (batas {MAX_LUFS})")
    if allow_corr and before["corr"] is not None and after["corr"] is not None:
        shift = abs(after["corr"] - before["corr"])
        if shift > MAX_CORR:
            reasons.append(f"korelasi stereo bergeser {shift:.3f} (batas {MAX_CORR})")
    return reasons


def hf_envelope_correlation(a: np.ndarray, b: np.ndarray, sr: int,
                            lo: float = 7000.0, hi: float = 16000.0) -> float | None:
    """Correlation of the 7-16 kHz frame envelopes, for source-vs-output proof."""
    hi = min(hi, sr * 0.45)
    if hi - lo < 1000.0:
        return None
    sos = signal.butter(4, [lo / (sr / 2.0), hi / (sr / 2.0)], btype="bandpass",
                        output="sos")
    ea = np.abs(signal.sosfilt(sos, _mono(a)))
    eb = np.abs(signal.sosfilt(sos, _mono(b)))
    n = min(ea.size, eb.size)
    task = max(1, sr // 100)
    m = (n // task) * task
    if m < task * 16:
        return None
    ea = ea[:m].reshape(-1, task).mean(axis=1)
    eb = eb[:m].reshape(-1, task).mean(axis=1)
    if ea.std() <= 1e-12 or eb.std() <= 1e-12:
        return None
    return float(np.corrcoef(ea, eb)[0, 1])


def compare(source: np.ndarray, output: np.ndarray, sr: int) -> dict:
    """Quality of an output against its source, in numbers a reader can check."""
    src = measure(source, sr)
    out = measure(output, sr)
    peak, weighted = band_delta(src, out)
    # loudness-normalise the tonal comparison so a deliberate level change is
    # not reported as a tonal one
    delta_lufs = float(out["lufs"] - src["lufs"])
    rms_delta = float(out["rms_db"] - src["rms_db"])
    corr_delta = (None if src["corr"] is None or out["corr"] is None
                  else float(out["corr"] - src["corr"]))
    hf_corr = hf_envelope_correlation(source, output, sr)
    return {
        "band_deviation_max_db": round(peak, 2),
        "band_deviation_weighted_db": round(weighted, 2),
        "rms_delta_db": round(rms_delta, 2),
        "lufs_delta": round(delta_lufs, 2),
        "stereo_corr_delta": None if corr_delta is None else round(corr_delta, 3),
        "bandwidth_source_hz": round(src["bandwidth"], 1),
        "bandwidth_output_hz": round(out["bandwidth"], 1),
        "hf_envelope_correlation": None if hf_corr is None else round(hf_corr, 3),
        "tonal_budget_db": MAX_BAND_DB,
    }
