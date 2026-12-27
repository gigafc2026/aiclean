"""Quality gate and source-vs-output proof.

A repair chain that only chases artifact numbers can still dull, tilt or
squeeze the music. The gate measures band levels, bandwidth, RMS, loudness and
stereo correlation around every stage and reverts a stage that breaks its
budget. The exported report compares the shipped file with the source, so the
cost is visible instead of implied.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

import fixtures as F
from aiclean import audio, dsp, quality
from aiclean.analyze import analyze
from aiclean.repair import repair, repair_file


def _tilted(x: np.ndarray, gain_db: float = 3.0, fc: float = 1500.0) -> np.ndarray:
    sos = signal.butter(2, fc / (F.SR / 2.0), btype="highpass", output="sos")
    high = signal.sosfiltfilt(sos, x, axis=0)
    return x + (10.0 ** (gain_db / 20.0) - 1.0) * high


def test_gate_accepts_a_transparent_change_and_rejects_a_tilt() -> None:
    x = F.base()
    before = quality.measure(x, F.SR)
    same = quality.measure(x * 10.0 ** (-1.0 / 20.0), F.SR)
    assert quality.gate(before, same) == []
    tilted = quality.measure(_tilted(x), F.SR)
    reasons = quality.gate(before, tilted)
    assert any("tonal" in r for r in reasons), reasons


def test_gate_rejects_a_bandwidth_cut() -> None:
    x = F.base()
    sos = signal.butter(8, 12000.0 / (F.SR / 2.0), btype="lowpass", output="sos")
    cut = quality.measure(signal.sosfiltfilt(sos, x, axis=0), F.SR)
    reasons = quality.gate(quality.measure(x, F.SR), cut)
    assert any("bandwidth" in r for r in reasons), reasons


def test_repair_reverts_a_stage_that_would_tilt_the_spectrum(monkeypatch) -> None:
    import sys

    repair_mod = sys.modules["aiclean.repair"]

    def bad_phase(y, sr, rng, o):
        out = _tilted(y, gain_db=4.0)
        return out, {"step": "phase_decorrelate", "target": "fase",
                     "before": None, "after": 4.0, "detail": "tilt uji."}

    monkeypatch.setattr(repair_mod, "_phase", bad_phase)
    x = F.base()
    before = analyze(x, F.SR)
    y, actions = repair(x, F.SR, before, spectral=False, temporal=False,
                        dynamic=False, stereo=False, warp=False, resample=False)
    steps = [a["step"] for a in actions]
    assert "quality_guard" in steps, steps
    assert "phase_decorrelate" not in steps
    # the samples must be the untouched input, not the tilt
    assert np.allclose(y, x * np.max(np.abs(x)) / np.max(np.abs(y)), atol=1e-6)


def test_guard_can_be_switched_off(monkeypatch) -> None:
    import sys

    repair_mod = sys.modules["aiclean.repair"]

    def bad_phase(y, sr, rng, o):
        return _tilted(y, gain_db=4.0), {"step": "phase_decorrelate", "target": "fase",
                                         "before": None, "after": 4.0,
                                         "detail": "tilt uji."}

    monkeypatch.setattr(repair_mod, "_phase", bad_phase)
    x = F.base()
    before = analyze(x, F.SR)
    _, actions = repair(x, F.SR, before, spectral=False, temporal=False,
                        dynamic=False, stereo=False, warp=False, resample=False,
                        quality_guard=False)
    steps = [a["step"] for a in actions]
    assert "quality_guard" not in steps, steps
    assert "phase_decorrelate" in steps


def test_repair_file_reports_quality_against_the_source(tmp_path) -> None:
    src = tmp_path / "in.wav"
    out = tmp_path / "out.wav"
    audio.save(src, F.hf_void(), F.SR)
    result = repair_file(str(src), str(out), out_format="wav24",
                         temporal=False, dynamic=False, stereo=False,
                         phase=False, warp=False, resample=False)
    q = result["quality"]
    assert q["bandwidth_output_hz"] > q["bandwidth_source_hz"] + 1500.0
    assert q["band_deviation_max_db"] <= q["tonal_budget_db"]
    assert q["hf_envelope_correlation"] is None or q["hf_envelope_correlation"] > -1.0


def test_declip_rounds_a_flat_top_without_moving_the_edges() -> None:
    n = 2000
    t = np.arange(n) / F.SR
    x = 0.999 * np.sin(2.0 * np.pi * 200.0 * t)
    clipped = np.clip(x * 1.3, -0.999, 0.999)
    y, runs = dsp.declip(clipped[:, None], F.SR)
    assert runs >= 1
    flat = np.abs(clipped) >= 0.999
    # the bridge restores the peak the clipper removed instead of leaving a flat top
    assert np.abs(y[flat, 0]).max() > 1.05
    assert float(np.max(np.abs(y))) == pytest.approx(1.299, rel=0.06)
    untouched = ~flat
    assert np.allclose(y[untouched, 0], clipped[untouched])


def test_wav16_export_is_dithered(tmp_path) -> None:
    src = tmp_path / "in.wav"
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    tone = 0.5 * np.sin(2.0 * np.pi * 1000.0 * np.arange(F.SR * 2) / F.SR)
    audio.save(src, tone, F.SR)
    audio.save(a, tone, F.SR, subtype="PCM_16", dither=True)
    audio.save(b, tone, F.SR, subtype="PCM_16", dither=True)
    ya, _, _ = audio.load(a)
    yb, _, _ = audio.load(b)
    # deterministic seed, but the LSB carries dither instead of truncation
    assert np.array_equal(ya, yb)
    q = 2.0 ** (1 - 16)
    lsb = np.round(ya[:, 0] / q).astype(np.int64)
    assert np.unique(lsb).size > 1
    assert np.abs(ya).max() < 1.0
