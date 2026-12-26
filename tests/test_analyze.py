"""Regression tests for analyzer decisions that are easy to get wrong.

HF tracking only says something when the midband moves. A steady signal has no
dynamics to follow, so a steady HF band there is the expected result and must
not be called an artifact. The second test keeps the other side honest: when the
midband really swings, a pasted-on HF band is still flagged.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import fixtures as F
from aiclean.analyze import analyze


def _hf_pasted_on_moving_bed() -> np.ndarray:
    """Deep midband swing with an HF layer that follows its envelope exactly."""
    rng = np.random.default_rng(F.SEED)
    x = F.base()
    n = x.shape[0]
    t = np.arange(n) / F.SR
    swing = 0.08 + 0.92 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t)) ** 2
    bed = 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * t)
    x = x * (swing / bed)[:, None]
    sos = signal.butter(8, [11000.0 / (F.SR / 2), 18000.0 / (F.SR / 2)],
                        btype="bandpass", output="sos")
    hf = signal.sosfiltfilt(sos, rng.standard_normal((n, 2)), axis=0) * swing[:, None]
    hf *= 0.05 / np.max(np.abs(hf))
    return x + hf


def test_steady_midband_is_not_called_hf_decoupled() -> None:
    """White noise is flat in every band: there is no tracking to measure."""
    rng = np.random.default_rng(F.SEED)
    x = 0.1 * rng.standard_normal((F.SR * 10, 1))
    ids = {f["id"] for f in analyze(x, F.SR)["findings"]}
    assert "hf_decoupled" not in ids, ids


def test_moving_midband_with_pasted_hf_is_still_flagged() -> None:
    """The gate must not silence the case the finding exists for."""
    ids = {f["id"] for f in analyze(_hf_pasted_on_moving_bed(), F.SR)["findings"]}
    assert "hf_decoupled" in ids, ids


def _rolled_off(cutoff_hz: float) -> np.ndarray:
    x = F.base()
    sos = signal.butter(8, cutoff_hz / (F.SR / 2.0), btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def test_mild_top_rolloff_is_not_a_lowpass_finding() -> None:
    """17.6 kHz sits in the 3 kHz free zone below the 20 kHz lossless reference."""
    ids = {f["id"] for f in analyze(_rolled_off(17600.0), F.SR)["findings"]}
    assert "lowpass" not in ids, ids


def test_heavy_brickwall_is_still_a_lowpass_finding() -> None:
    ids = {f["id"] for f in analyze(F.hf_void(), F.SR)["findings"]}
    assert "lowpass" in ids, ids
