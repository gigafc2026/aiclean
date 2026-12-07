"""Small, dependency-light DSP helpers shared by the analyser and the repair chain.

Everything here works on float64 numpy arrays shaped (samples,) or (samples, channels).
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d

N_FFT = 4096
HOP = 1024
EPS = 1e-20


def window(n: int) -> np.ndarray:
    """Periodic Hann window (correct for overlap-add)."""
    return signal.get_window("hann", n, fftbins=True)


def to_db(power: np.ndarray, floor: float = -200.0) -> np.ndarray:
    """Power -> dB, with a floor so log() never explodes."""
    return np.maximum(10.0 * np.log10(np.maximum(power, 10.0 ** (floor / 10.0))), floor)


def stft(x: np.ndarray, sr: int, n_fft: int = N_FFT, hop: int = HOP):
    """Short-time Fourier transform of a mono signal.

    Returns (S[frames, bins] complex, freqs[bins] in Hz).
    The signal is zero-padded so every sample belongs to a whole frame.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = window(n_fft)
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))
    frames = 1 + (x.shape[0] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    S = np.fft.rfft(x[idx] * win, axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return S, freqs


def istft(S: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    """Weighted overlap-add inverse of :func:`stft`."""
    win = window(n_fft)
    frames = S.shape[0]
    y = np.zeros((frames - 1) * hop + n_fft)
    wsum = np.zeros_like(y)
    w2 = win ** 2
    for i in range(frames):
        seg = np.fft.irfft(S[i], n=n_fft) * win
        a = i * hop
        y[a:a + n_fft] += seg
        wsum[a:a + n_fft] += w2
    y /= np.maximum(wsum, 1e-8)
    return y[:length]


def smooth_db(values: np.ndarray, bins: int) -> np.ndarray:
    bins = max(3, int(bins) | 1)
    return uniform_filter1d(values, bins, mode="nearest")


def bin_width(freqs: np.ndarray) -> float:
    return float(freqs[1] - freqs[0])


def envelope(x: np.ndarray, sr: int, attack_ms: float = 15.0, release_ms: float = 140.0) -> np.ndarray:
    """Fast-attack / slow-release amplitude follower, normalised to its own 95th percentile."""
    a = np.abs(x)
    if a.ndim > 1:
        a = a.max(axis=1)
    n = max(3, int(attack_ms * sr / 1000.0))
    peak = maximum_filter1d(a, size=n, origin=-(n // 2), mode="nearest")
    # one-pole release, implemented as an IIR low pass on the rectified peak signal
    tau = max(1.0, release_ms * sr / 1000.0)
    alpha = np.exp(-1.0 / tau)
    b, a_coef = [1.0 - alpha], [1.0, -alpha]
    env = signal.lfilter(b, a_coef, peak)
    ref = np.percentile(env, 95) if env.size else 0.0
    if ref <= 1e-12:
        return np.zeros_like(env)
    return np.clip(env / ref, 0.0, 1.0)


def highpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = sr / 2.0
    if cutoff_hz <= 0 or cutoff_hz >= nyq * 0.9:
        return x
    sos = signal.butter(order, cutoff_hz / nyq, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def notch(x: np.ndarray, sr: int, freq_hz: float, bandwidth_hz: float) -> np.ndarray:
    """Zero-phase notch (Q derived from the requested bandwidth)."""
    nyq = sr / 2.0
    bandwidth_hz = max(20.0, min(bandwidth_hz, 400.0))
    if freq_hz <= 20 or freq_hz >= nyq * 0.98:
        return x
    q = float(np.clip(freq_hz / bandwidth_hz, 8.0, 90.0))
    b, a = signal.iirnotch(freq_hz / nyq, q)
    sos = signal.tf2sos(b, a)
    return signal.sosfiltfilt(sos, x, axis=0)


def resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if target_sr == sr:
        return x
    g = np.gcd(int(sr), int(target_sr))
    return signal.resample_poly(x, target_sr // g, sr // g, axis=0)


def f0_estimate(x: np.ndarray, sr: int) -> float | None:
    """Crude autocorrelation pitch estimate over 60-400 Hz, used only for context."""
    seg = np.asarray(x[: min(len(x), sr * 2)], dtype=np.float64)
    if seg.ndim > 1:
        seg = seg.mean(axis=1)
    seg = seg - seg.mean()
    if seg.size < sr // 4 or np.max(np.abs(seg)) < 1e-9:
        return None
    ac = np.correlate(seg, seg, mode="full")[seg.size - 1:]
    ac = ac / (ac[0] + EPS)
    lo, hi = int(sr / 400.0), min(int(sr / 60.0), ac.size - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / lag) if ac[lag] > 0.3 else None
