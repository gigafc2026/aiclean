"""Micro time warp: slow sinusoidal resampling that shifts pitch by at most 0.3%.

Modern watermarks spread their bits over the whole spectrum and stay synced to
time/frequency blocks. A slow, tiny speed wobble keeps the duration and level
intact and is too small to hear as out of tune, but it breaks that block sync.
The tests verify the size and shape of the speed curve, and that the repair
step runs when enabled and disappears when skipped.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

import fixtures as F
from aiclean import dsp
from aiclean.analyze import analyze
from aiclean.repair import repair


def test_micro_warp_speed_stays_in_range_and_follows_a_slow_wave() -> None:
    sr = F.SR
    n = int(sr * 24.0)
    t = np.arange(n) / sr
    f0 = 1000.0
    x = np.sin(2.0 * np.pi * f0 * t)
    y, info = dsp.micro_warp(x, sr, np.random.default_rng(F.SEED))

    assert y.shape == x.shape
    assert 0.15 <= info["speed_pct"] <= 0.30
    assert 8.0 <= info["cycle_s"] <= 12.0

    # instantaneous frequency from the analytic signal; trim Hilbert edges
    phase = np.unwrap(np.angle(signal.hilbert(y)))
    inst = np.diff(phase) * sr / (2.0 * np.pi)
    inst = inst[int(0.5 * sr):-int(0.5 * sr)]
    dev = inst / f0 - 1.0
    depth = info["speed_pct"] / 100.0
    assert np.max(np.abs(dev)) <= depth * 1.20 + 0.0002
    assert np.max(np.abs(dev)) >= depth * 0.40

    # speed swings both ways over the file instead of a constant pitch offset
    block = int(0.25 * sr)
    means = [float(np.mean(dev[i:i + block]))
             for i in range(0, dev.size - block, block)]
    assert max(means) - min(means) > depth * 0.4
    assert min(means) < 0.0 < max(means)


def test_micro_warp_keeps_length_level_and_stereo_image() -> None:
    x = F.base()
    y, info = dsp.micro_warp(x, F.SR, np.random.default_rng(F.SEED))
    assert info["speed_pct"] > 0
    assert y.shape == x.shape

    rms_delta = 20.0 * np.log10(
        np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2))
    )
    assert abs(rms_delta) < 0.2, rms_delta

    before, after = analyze(x, F.SR)["metrics"], analyze(y, F.SR)["metrics"]
    assert abs(after["lufs_i"] - before["lufs_i"]) < 0.2
    assert abs(after["stereo_correlation"] - before["stereo_correlation"]) < 0.02
    # the read head really moved: output is not a bit-exact copy
    assert not np.array_equal(x, y)


def test_micro_warp_is_deterministic_with_fixed_seed() -> None:
    x = F.base()
    first, info_a = dsp.micro_warp(x, F.SR, np.random.default_rng(F.SEED))
    second, info_b = dsp.micro_warp(x, F.SR, np.random.default_rng(F.SEED))
    assert np.array_equal(first, second)
    assert info_a == info_b


def test_repair_reports_warp_step_and_skip_turns_it_off() -> None:
    x = F.base()
    before = analyze(x, F.SR)
    y, actions = repair(x, F.SR, before, spectral=False, temporal=False,
                        dynamic=False, stereo=False, phase=False, resample=False)
    steps = [a["step"] for a in actions]
    assert "micro_warp" in steps, steps
    assert y.shape == x.shape

    _, off = repair(x, F.SR, before, spectral=False, temporal=False,
                    dynamic=False, stereo=False, phase=False, warp=False,
                    resample=False)
    assert "micro_warp" not in [a["step"] for a in off]
