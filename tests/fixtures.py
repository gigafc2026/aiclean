"""Deterministic synthetic fixtures for the processor regression tests.

Every case is generated from a fixed seed, so a change in any processor shows up
as a changed measurement rather than as a flaky test. Nothing here is audio of
anyone else's: it is all synthesised on the spot.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

SR = 44100
DUR = 6.0
SEED = 7


def _harmonics(t: np.ndarray, rng: np.random.Generator, freqs, amps) -> np.ndarray:
    out = np.zeros_like(t)
    for f, a in zip(freqs, amps):
        out += a * np.sin(2 * np.pi * f * t + rng.uniform(0.0, 2 * np.pi))
    return out


def base(seed: int = SEED) -> np.ndarray:
    """Music-like stereo bed with a natural stereo image (corr ~0.5)."""
    rng = np.random.default_rng(seed)
    n = int(SR * DUR)
    t = np.arange(n) / SR
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * t)

    left = _harmonics(t, rng, (110, 220, 330, 660, 1320, 2640),
                      (0.50, 0.30, 0.18, 0.10, 0.06, 0.04)) * env
    other = _harmonics(t, rng, (165, 495, 990, 1980),
                       (0.35, 0.20, 0.12, 0.07)) * env
    # a positive, natural stereo image (corr around 0.7): high enough to be a
    # real mix, low enough that the stereo processor leaves it alone
    right = 0.65 * left + 0.75 * other
    left = left + 0.004 * rng.standard_normal(n)
    right = right + 0.004 * rng.standard_normal(n)

    x = np.stack([left, right], axis=1)
    return x / (np.max(np.abs(x)) * 1.6)


def hf_void(seed: int = SEED) -> np.ndarray:
    """Same bed, brickwalled at 11 kHz: the spectral processor must extend it."""
    x = base(seed)
    sos = signal.butter(8, 11000.0 / (SR / 2.0), btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def digital_silence(seed: int = SEED) -> np.ndarray:
    """A 0.5 s block of exact zeros well inside the file."""
    x = base(seed)
    a, b = int(2.5 * SR), int(3.0 * SR)
    x[a:b, :] = 0.0
    return x


def machine_grid(seed: int = SEED) -> np.ndarray:
    """Click train on a perfect 0.25 s grid: 240 onsets/min, CV ~0."""
    rng = np.random.default_rng(seed)
    n = int(SR * DUR)
    x = 0.004 * rng.standard_normal((n, 2))
    period = int(0.25 * SR)
    click_len = int(0.05 * SR)
    t = np.arange(click_len) / SR
    burst = np.sin(2 * np.pi * 1000.0 * t) * np.exp(-t * 90.0)
    for start in range(0, n - click_len, period):
        x[start:start + click_len, 0] += burst
        x[start:start + click_len, 1] += 0.9 * burst
    return x / (np.max(np.abs(x)) * 1.4)


def stereo_duplicate(seed: int = SEED) -> np.ndarray:
    """Identical L/R: the stereo processor must rebuild a side channel."""
    x = base(seed)
    return np.stack([x[:, 0], x[:, 0]], axis=1)


CASES = {
    "hf_void": hf_void,
    "digital_silence": digital_silence,
    "machine_grid": machine_grid,
    "stereo_duplicate": stereo_duplicate,
}

# The finding each case is built to produce, and the processor that must react.
EXPECTED_FINDING = {
    "hf_void": "lowpass",
    "digital_silence": "digital_silence",
    "machine_grid": "machine_grid",
    "stereo_duplicate": "mono_dup",
}
EXPECTED_STEP = {
    "hf_void": "spectral_bandwidth",
    "digital_silence": "spectral_room_tone",
    "machine_grid": "temporal_shift",
    "stereo_duplicate": "stereo_field",
}
