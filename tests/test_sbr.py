"""Spectral band replication: phase-locked harmonics, envelope following.

The hybrid HF fill must not be a noise bed. Transposing the 3-7 kHz band by
whole harmonics keeps every new partial locked to the source phase, and the
level is set per frame from the source band, so the new top follows attacks and
decays. The tests check phase lock, envelope tracking, the requested depth and
that nothing below the boundary is touched.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

import fixtures as F
from aiclean import dsp


def _am_tone(freq: float = 4000.0, seconds: float = 4.0) -> np.ndarray:
    n = int(F.SR * seconds)
    t = np.arange(n) / F.SR
    am = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t)
    return 0.25 * am * np.sin(2.0 * np.pi * freq * t)


def _analytic_phase(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(4, [lo / (F.SR / 2.0), hi / (F.SR / 2.0)],
                        btype="bandpass", output="sos")
    return np.unwrap(np.angle(signal.hilbert(signal.sosfiltfilt(sos, x))))


def _band_db(x: np.ndarray, lo: float, hi: float) -> float:
    x = x.mean(axis=1) if x.ndim > 1 else x
    f, p = signal.welch(x, fs=F.SR, nperseg=min(16384, x.size))
    sel = (f >= lo) & (f <= hi)
    return float(10.0 * np.log10(max(float(np.mean(p[sel])), 1e-30)))


def test_sbr_puts_the_harmonics_on_integer_multiples() -> None:
    f0 = 4000.0
    hf, info = dsp.band_sbr(_am_tone(f0), F.SR, np.random.default_rng(F.SEED))
    assert info["source_hz"] == (3000.0, 7000.0)
    assert info["out_hz"][0] >= 7000.0
    above = _band_db(hf, 7800, 8200)      # second harmonic
    between = _band_db(hf, 9500, 10500)   # not a multiple of f0
    assert above - between > 25.0, (above, between)


def test_sbr_new_partials_stay_phase_locked_to_the_source() -> None:
    f0 = 4000.0
    src = _am_tone(f0)
    hf, _ = dsp.band_sbr(src, F.SR, np.random.default_rng(F.SEED))
    p_src = _analytic_phase(src, 3800, 4200)
    p_new = _analytic_phase(hf, 7800, 8200)
    n = min(p_src.size, p_new.size)
    # the second harmonic tracks 2x the source phase; jitter is tiny
    resid = p_new[2000:n - 2000] - 2.0 * p_src[2000:n - 2000]
    resid = resid - np.mean(resid)
    assert float(np.std(resid)) < 0.35


def test_sbr_level_follows_the_source_band_envelope() -> None:
    src = _am_tone()
    hf, _ = dsp.band_sbr(src, F.SR, np.random.default_rng(F.SEED))
    sos = signal.butter(4, [3000 / (F.SR / 2.0), 7000 / (F.SR / 2.0)],
                        btype="bandpass", output="sos")
    env_src = np.abs(signal.sosfiltfilt(sos, src))
    env_new = np.abs(signal.sosfiltfilt(sos, hf))
    step = F.SR // 100
    m = (env_src.size // step) * step
    a = env_src[:m].reshape(-1, step).mean(axis=1)
    b = env_new[:m].reshape(-1, step).mean(axis=1)
    assert float(np.corrcoef(a, b)[0, 1]) > 0.9


@pytest.mark.parametrize("depth", [-12.0, -16.0, -20.0])
def test_sbr_layer_sits_at_the_requested_depth(depth: float) -> None:
    src = _am_tone()
    hf, _ = dsp.band_sbr(src, F.SR, np.random.default_rng(F.SEED), depth_db=depth)
    src_db = _band_db(src, 3000, 7000)
    hf_db = _band_db(hf, 7800, 15800)
    assert hf_db - src_db == pytest.approx(depth, abs=3.5)


def test_sbr_keeps_length_and_leaves_the_source_band_empty() -> None:
    x = F.base()
    hf, _ = dsp.band_sbr(x, F.SR, np.random.default_rng(F.SEED))
    assert hf.shape == x.shape
    low = _band_db(x, 100, 2500)
    leak = _band_db(hf, 100, 2500)
    assert leak < low - 40.0, (low, leak)


def test_hybrid_fill_is_reported_as_hybrid_not_pure_waveshaping() -> None:
    from aiclean.analyze import analyze
    from aiclean.repair import repair

    x = F.hf_void()
    before = analyze(x, F.SR)
    _, actions = repair(x, F.SR, before, temporal=False, dynamic=False,
                        stereo=False, phase=False, warp=False, resample=False)
    step = next(a for a in actions if a["step"] == "spectral_bandwidth")
    assert "spectral band replication" in step["detail"]
    assert step["method"] == "hybrid"
    assert step.get("synthetic") is True
