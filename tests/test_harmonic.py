"""Harmonic HF fill: new highs must be harmonics of the source, not noise.

The spectral processor shapes the 3-7 kHz band with a light asymmetric
non-linearity and band-passes the result to 7-16 kHz. A pure tone in the
source band must come out as clean partials at integer multiples (2f, 3f, ...),
and changing the fundamental must move those partials with it.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import fixtures as F
from aiclean import dsp


def _spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mono = x if x.ndim == 1 else x.mean(axis=1)
    f, p = signal.welch(mono, fs=F.SR, nperseg=16384)
    return f, p


def _band_db(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    sel = (f >= lo) & (f <= hi)
    return float(10.0 * np.log10(max(float(np.mean(p[sel])), 1e-30)))


def _tone(freq: float, seconds: float = 4.0) -> np.ndarray:
    n = int(F.SR * seconds)
    t = np.arange(n) / F.SR
    return 0.25 * np.sin(2.0 * np.pi * freq * t)


def test_waveshaper_makes_even_and_odd_harmonics_locked_to_the_fundamental() -> None:
    f0 = 4000.0
    hf, info = dsp.harmonic_hf(_tone(f0), F.SR, np.random.default_rng(F.SEED))
    f, p = _spectrum(hf)

    even_db = _band_db(f, p, 2 * f0 - 30, 2 * f0 + 30)
    odd_db = _band_db(f, p, 3 * f0 - 30, 3 * f0 + 30)
    beside_db = _band_db(f, p, 9500, 10500)  # not a multiple of 4000 Hz
    assert even_db > -70.0, even_db
    assert odd_db > -70.0, odd_db
    # partials sit on 2f and 3f, not on a noise floor between them
    assert even_db - beside_db > 25.0, (even_db, beside_db)
    assert odd_db - beside_db > 25.0, (odd_db, beside_db)
    assert info["out_hz"][0] >= 7000.0 and info["out_hz"][1] <= 16000.0


def test_waveshaper_partials_follow_the_fundamental_frequency() -> None:
    for f0, second, third in ((4000.0, 8000.0, 12000.0), (4500.0, 9000.0, 13500.0)):
        hf, _ = dsp.harmonic_hf(_tone(f0), F.SR, np.random.default_rng(F.SEED))
        f, p = _spectrum(hf)
        on_second = _band_db(f, p, second - 25, second + 25)
        on_third = _band_db(f, p, third - 25, third + 25)
        elsewhere = _band_db(f, p, 7600, 7900)
        assert on_second - elsewhere > 25.0, (f0, on_second, elsewhere)
        assert on_third - elsewhere > 25.0, (f0, on_third, elsewhere)


def test_bandwidth_extension_mixes_shaped_harmonics_not_noise() -> None:
    """The spectral step's detail must describe harmonic shaping of 3-7 kHz."""
    x = F.hf_void()
    from aiclean.analyze import analyze
    from aiclean.repair import repair

    before = analyze(x, F.SR)
    _, actions = repair(x, F.SR, before, temporal=False, dynamic=False,
                        stereo=False, phase=False, warp=False)
    step = next(a for a in actions if a["step"] == "spectral_bandwidth")
    assert "waveshaping" in step["detail"]
    assert "3000-7000 Hz" in step["detail"]
    assert "bed noise" in step["detail"]
    assert "sintetis" in step["detail"]
    assert step.get("synthetic") is True


def test_texture_restore_also_uses_shaped_harmonics() -> None:
    """The HF smoothing fix must mix shaped harmonics, not random noise."""
    x = F.digital_silence()
    from aiclean.analyze import analyze
    from aiclean.repair import repair

    before = analyze(x, F.SR)
    _, actions = repair(x, F.SR, before, temporal=False, dynamic=False,
                        stereo=False, phase=False, warp=False)
    step = next(a for a in actions if a["step"] == "spectral_texture")
    assert "waveshaping" in step["detail"]
    assert "3000-7000 Hz" in step["detail"]
