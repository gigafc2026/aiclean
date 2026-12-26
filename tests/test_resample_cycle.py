"""Sample-rate cycle with TPDF dither, and the MP3 CBR 320 stereo export.

Neural codecs leave quantisation traces on their own sample-rate grid. A round
trip through unrelated grids (44.1 -> 48 -> 32 -> 44.1 kHz), dithering and
requantising between hops, randomises those traces. The MP3 profile must stay
CBR 320 kb/s, 44.1 kHz and stereo even for a mono source.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy import signal

import fixtures as F
from aiclean import audio, dsp
from aiclean.analyze import analyze
from aiclean.repair import repair


def test_tpdf_dither_is_triangular_and_lands_on_the_lsb_grid() -> None:
    bits = 16
    q = 2.0 ** (1 - bits)
    y = dsp.tpdf_quantize(np.zeros(400_000), bits, np.random.default_rng(F.SEED))
    # every output sits on the 16-bit grid
    assert np.allclose(y / q, np.round(y / q), atol=1e-9)
    assert np.max(np.abs(y)) <= q * (1 + 1e-9)
    # with zero input the output is nonzero only when |dither| > 0.5 LSB.
    # A triangular PDF spends 25% of its time there; uniform or Gaussian differ.
    nonzero = float(np.mean(y != 0.0))
    assert 0.22 < nonzero < 0.28, nonzero
    assert abs(float(np.mean(y))) < 0.05 * q


def test_sample_rate_cycle_runs_chain_keeps_length_level_and_stereo() -> None:
    x = F.base()
    y, info = dsp.sample_rate_cycle(x, F.SR, np.random.default_rng(F.SEED))
    assert info["chain_hz"] == [44100, 48000, 32000, 44100]
    assert info["dither_bits"] == 16
    assert y.shape == x.shape
    assert not np.array_equal(x, y)

    rms_delta = 20.0 * np.log10(
        np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2))
    )
    assert abs(rms_delta) < 0.25, rms_delta

    before, after = analyze(x, F.SR)["metrics"], analyze(y, F.SR)["metrics"]
    assert abs(after["lufs_i"] - before["lufs_i"]) < 0.25
    assert abs(after["stereo_correlation"] - before["stereo_correlation"]) < 0.02
    # the 32 kHz stop limits Nyquist to 16 kHz: energy well above it disappears
    f, p0 = signal.welch(x.mean(axis=1), fs=F.SR, nperseg=8192)
    _, p1 = signal.welch(y.mean(axis=1), fs=F.SR, nperseg=8192)
    top = (f >= 18000) & (f <= 21000)
    drop = 10.0 * np.log10(max(float(np.mean(p0[top])), 1e-30)) - \
        10.0 * np.log10(max(float(np.mean(p1[top])), 1e-30))
    assert drop > 25.0, drop


def test_sample_rate_cycle_is_deterministic_with_fixed_seed() -> None:
    x = F.base()
    first, info_a = dsp.sample_rate_cycle(x, F.SR, np.random.default_rng(F.SEED))
    second, info_b = dsp.sample_rate_cycle(x, F.SR, np.random.default_rng(F.SEED))
    assert np.array_equal(first, second)
    assert info_a == info_b


def test_repair_reports_cycle_step_and_skip_turns_it_off() -> None:
    x = F.base()
    before = analyze(x, F.SR)
    base = dict(spectral=False, temporal=False, dynamic=False, stereo=False,
                phase=False, warp=False)
    y, actions = repair(x, F.SR, before, **base)
    step = next(a for a in actions if a["step"] == "sample_rate_cycle")
    assert "44100 → 48000 → 32000 → 44100 Hz" in step["detail"]
    assert "TPDF" in step["detail"]
    assert y.shape == x.shape

    _, off = repair(x, F.SR, before, **base, resample=False)
    assert "sample_rate_cycle" not in [a["step"] for a in off]


def test_mp3_export_is_cbr_320_44100_stereo(tmp_path) -> None:
    from aiclean.repair import repair_file

    assert audio.FORMATS["mp3"]["sample_rate"] == 44100
    assert "CBR 320" in audio.FORMATS["mp3"]["label"]
    assert "stereo" in audio.FORMATS["mp3"]["label"]

    # a mono source must still ship as a 44.1 kHz stereo CBR 320 MP3
    src = tmp_path / "mono.wav"
    audio.save(src, F.base()[:, :1], F.SR)
    out = tmp_path / "out.mp3"
    repair_file(str(src), str(out), out_format="mp3",
                spectral=False, temporal=False, dynamic=False, stereo=False,
                phase=False, warp=False, resample=False)
    info = audio.probe(out)
    assert "mp3" in info.codec.lower()
    assert info.sample_rate == 44100
    assert info.channels == 2
    assert info.bitrate_kbps == pytest.approx(320.0, abs=1.0)
    # CBR: the file size matches 320 kb/s over its duration
    kbps = os.path.getsize(out) * 8.0 / info.duration_s / 1000.0
    assert kbps == pytest.approx(320.0, abs=8.0)


def test_mp3_is_the_default_profile_for_cli_gui_and_engine(tmp_path) -> None:
    from aiclean.cli import build_parser
    from aiclean.repair import repair_file

    assert audio.DEFAULT_FORMAT == "mp3"
    cli = build_parser().parse_args(["repair", "lagu.flac"])
    assert cli.format == "mp3"

    # engine default export without out_format lands on .mp3, 44.1 kHz stereo CBR 320
    src = tmp_path / "in.wav"
    audio.save(src, F.base(), F.SR)
    dst = tmp_path / "default-export"
    result = repair_file(str(src), str(dst), spectral=False, temporal=False,
                         dynamic=False, stereo=False, phase=False, warp=False,
                         resample=False)
    out = tmp_path / "default-export.mp3"
    assert result["format"] == "mp3"
    assert result["output"] == str(out)
    assert out.is_file()
    info = audio.probe(out)
    assert info.sample_rate == 44100
    assert info.channels == 2
    assert info.bitrate_kbps == pytest.approx(320.0, abs=1.0)
    # lossless masters stay selectable
    assert audio.FORMATS["wav24"]["ext"] == ".wav"
    assert audio.FORMATS["wav16"]["ext"] == ".wav"


def test_resample_cut_above_16k_is_refilled_before_mp3_export(tmp_path) -> None:
    """The 32 kHz stop must not make the exported MP3 score worse via lowpass."""
    from aiclean.repair import repair_file

    src = tmp_path / "fullband.wav"
    audio.save(src, F.base(), F.SR)
    out = tmp_path / "out.mp3"
    result = repair_file(str(src), str(out), spectral=True, temporal=False,
                         dynamic=False, stereo=False, phase=False, warp=False)
    after = result["after"]
    ids = {f["id"] for f in after["findings"]}
    assert "lowpass" not in ids, ids
    assert after["metrics"]["effective_bandwidth_hz"] > 19000.0
    assert after["score"] <= result["before"]["score"]
    step = next(a for a in result["actions"] if a["step"] == "spectral_bandwidth")
    assert "HF 16000-" in step["detail"]
    assert "Siklus sample-rate" in step["detail"]
    assert step["after"] > 19000.0
