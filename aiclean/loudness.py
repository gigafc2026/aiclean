"""Loudness and true-peak measurement (ITU-R BS.1770-4 / EBU R128).

Two numbers that a per-sample meter cannot give:

``integrated_lufs``
    K-weighted, gated loudness over the whole file. This is what streaming
    platforms normalise against, so it is the number to compare a release with.
``true_peak_db``
    Peak of the reconstructed analog waveform (4x oversampled), in dBTP. A
    sample-peak normalisation to -1.0 dBFS routinely lands above 0 dBTP once the
    codec and the DAC interpolate between samples.

Both work on float64 arrays shaped (samples,) or (samples, channels).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
OVERSAMPLE = 4
CHUNK_S = 10.0
CONTEXT_S = 0.25


def _high_shelf(sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Stage 1 of the K-weighting filter: +4 dB shelf above ~1.7 kHz."""
    gain, q, fc = 4.0, 0.7071752369554196, 1681.974450955533
    a = 10.0 ** (gain / 40.0)
    w0 = 2.0 * np.pi * fc / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw, sqrt_a = np.cos(w0), np.sqrt(a)
    b = np.array([
        a * ((a + 1) + (a - 1) * cosw + 2 * sqrt_a * alpha),
        -2 * a * ((a - 1) + (a + 1) * cosw),
        a * ((a + 1) + (a - 1) * cosw - 2 * sqrt_a * alpha),
    ])
    den = np.array([
        (a + 1) - (a - 1) * cosw + 2 * sqrt_a * alpha,
        2 * ((a - 1) - (a + 1) * cosw),
        (a + 1) - (a - 1) * cosw - 2 * sqrt_a * alpha,
    ])
    return b / den[0], den / den[0]


def _high_pass(sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Stage 2 of the K-weighting filter: ~38 Hz high-pass."""
    q, fc = 0.5003270373238773, 38.13547087602444
    w0 = 2.0 * np.pi * fc / sr
    alpha, cosw = np.sin(w0) / (2.0 * q), np.cos(w0)
    b = np.array([(1 + cosw) / 2, -(1 + cosw), (1 + cosw) / 2])
    den = np.array([1 + alpha, -2 * cosw, 1 - alpha])
    return b / den[0], den / den[0]


def integrate_loudness(x: np.ndarray, sr: int) -> float | None:
    """Integrated loudness in LUFS, or None when the file is effectively silent."""
    y = np.asarray(x, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.size == 0 or sr <= 0:
        return None
    for b, a in (_high_shelf(sr), _high_pass(sr)):
        y = signal.lfilter(b, a, y, axis=0)

    block = max(1, int(round(0.4 * sr)))
    step = max(1, int(round(0.1 * sr)))
    if y.shape[0] < block:
        y = np.pad(y, ((0, block - y.shape[0]), (0, 0)))
    n_blocks = 1 + (y.shape[0] - block) // step
    # cumulative sum per channel: every 400 ms block mean square at once
    cs = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), y ** 2]), axis=0)
    starts = np.arange(n_blocks) * step
    power = (cs[starts + block] - cs[starts]) / block      # (blocks, channels)
    z = power.sum(axis=1)                                   # channel weights are 1.0
    loud = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-20))

    above_abs = loud > ABSOLUTE_GATE_LUFS
    if not above_abs.any():
        return None
    gated = -0.691 + 10.0 * np.log10(max(float(np.mean(z[above_abs])), 1e-20))
    keep = above_abs & (loud > gated + RELATIVE_GATE_LU)
    if not keep.any():
        keep = above_abs
    return round(float(-0.691 + 10.0 * np.log10(max(float(np.mean(z[keep])), 1e-20))), 2)


def true_peak_db(x: np.ndarray, sr: int, oversample: int = OVERSAMPLE) -> float | None:
    """True peak in dBTP, measured by oversampling the waveform.

    Processed in chunks with context on both sides; the edges of each upsampled
    chunk are discarded so filter ringing cannot invent a peak.
    """
    y = np.asarray(x, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.size == 0 or sr <= 0:
        return None
    n = y.shape[0]
    block = max(1, int(CHUNK_S * sr))
    ctx = max(1, int(CONTEXT_S * sr))
    peak = 0.0
    for start in range(0, n, block):
        stop = min(n, start + block)
        lo, hi = max(0, start - ctx), min(n, stop + ctx)
        up = signal.resample_poly(y[lo:hi], oversample, 1, axis=0, window=("kaiser", 5.0))
        a = (start - lo) * oversample
        b = min(up.shape[0], (stop - lo) * oversample)
        if b > a:
            peak = max(peak, float(np.max(np.abs(up[a:b]))))
    if peak <= 0.0:
        return None
    return round(20.0 * float(np.log10(peak)), 2)


def measure(x: np.ndarray, sr: int) -> dict:
    """Both numbers, shaped for the metrics table."""
    return {"true_peak_dbtp": true_peak_db(x, sr), "lufs_i": integrate_loudness(x, sr)}


def gain_to_true_peak(x: np.ndarray, sr: int, target_db: float) -> float:
    """Linear gain that puts the true peak on ``target_db`` (1.0 if already below)."""
    cur = true_peak_db(x, sr)
    if cur is None or cur <= -199.0 or cur <= target_db:
        return 1.0
    return float(10.0 ** ((target_db - cur) / 20.0))
