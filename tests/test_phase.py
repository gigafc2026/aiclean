"""Phase decorrelation: the all-pass chain must move phase, not magnitude.

A generator leaves inter-frequency phase relationships that are too regular.
The chain of first-order all-pass stages with very slow LFOs breaks those
relationships. The tests keep both sides honest: the waveform and its
zero-lag correlation must change, while the magnitude spectrum, RMS and
loudness must stay where they were.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import fixtures as F
from aiclean import dsp
from aiclean.analyze import analyze
from aiclean.repair import repair


def _third_octave_deviation_db(before: np.ndarray, after: np.ndarray) -> float:
    f, p0 = signal.welch(before.mean(axis=1), fs=F.SR, nperseg=8192)
    _, p1 = signal.welch(after.mean(axis=1), fs=F.SR, nperseg=8192)
    fc = 100.0
    levels: list[tuple[float, float]] = []
    while fc * 1.12 <= 16000.0:
        sel = (f >= fc / 1.06) & (f < fc * 1.06)
        if sel.sum() >= 2:
            l0 = 10.0 * np.log10(max(float(np.mean(p0[sel])), 1e-30))
            l1 = 10.0 * np.log10(max(float(np.mean(p1[sel])), 1e-30))
            levels.append((l0, abs(l1 - l0)))
        fc *= 2.0 ** (1.0 / 3.0)
    # ignore bands >40 dB below the loudest band: only noise-floor residue
    floor = max(l0 for l0, _ in levels) - 40.0
    return max(d for l0, d in levels if l0 >= floor)


def test_allpass_chain_shifts_phase_without_touching_magnitude() -> None:
    x = F.base()
    rng = np.random.default_rng(F.SEED)
    y = dsp.phase_decorrelate(x, F.SR, rng)

    # phase really moved: the waveform no longer lines up sample for sample
    corr = float(np.corrcoef(x.mean(axis=1), y.mean(axis=1))[0, 1])
    assert abs(corr) < 0.9, corr

    # volume and tonal balance did not move
    rms_delta = 20.0 * np.log10(
        np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2))
    )
    assert abs(rms_delta) < 0.15, rms_delta
    assert _third_octave_deviation_db(x, y) < 0.5

    # loudness (K-weighted) only sees magnitude, so it must stay put too
    before, after = analyze(x, F.SR)["metrics"], analyze(y, F.SR)["metrics"]
    assert abs(after["lufs_i"] - before["lufs_i"]) < 0.15
    assert abs(after["stereo_correlation"] - before["stereo_correlation"]) < 0.01


def test_allpass_chain_is_deterministic_with_fixed_seed() -> None:
    x = F.base()
    first = dsp.phase_decorrelate(x, F.SR, np.random.default_rng(F.SEED))
    second = dsp.phase_decorrelate(x, F.SR, np.random.default_rng(F.SEED))
    assert np.array_equal(first, second)


def test_repair_reports_phase_step_and_skip_turns_it_off() -> None:
    x = F.base()
    before = analyze(x, F.SR)
    y, actions = repair(x, F.SR, before, spectral=False, temporal=False,
                        dynamic=False, stereo=False, warp=False, resample=False)
    steps = [a["step"] for a in actions]
    assert "phase_decorrelate" in steps, steps
    assert _third_octave_deviation_db(x, y) < 0.5

    _, off = repair(x, F.SR, before, spectral=False, temporal=False,
                    dynamic=False, stereo=False, phase=False, warp=False,
                    resample=False)
    assert "phase_decorrelate" not in [a["step"] for a in off]
