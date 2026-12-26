"""Sample-rate cycle with TPDF dither, safe rate selection, and MP3 export.

Neural codecs leave quantisation traces on their own sample-rate grid. A round
trip through unrelated grids (44.1 -> 48 -> 40 -> 44.1 kHz, dropping any stop
whose Nyquist would cut the source band), dithering and requantising between
hops, randomises those traces. The cycle must not cut existing bandwidth and
must not trigger synthetic HF refill. The MP3 profile must stay CBR 320 kb/s,
44.1 kHz and stereo even for a mono source.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy import signal

import fixtures as F
from aiclean import audio, dsp
from aiclean.analyze import analyze, analyze_file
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
    before = analyze(x, F.SR)
    y, info = dsp.sample_rate_cycle(
        x, F.SR, np.random.default_rng(F.SEED),
        content_bw_hz=float(before["metrics"]["effective_bandwidth_hz"]),
    )
    # F.base() reaches 22.05 kHz, so the 40 kHz stop (Nyquist 20 kHz) is skipped
    assert info["chain_hz"] == [44100, 48000, 44100]
    assert info["skipped_hz"] == [40000]
    assert info["dither_bits"] == 16
    assert y.shape == x.shape
    assert not np.array_equal(x, y)

    rms_delta = 20.0 * np.log10(
        np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2))
    )
    assert abs(rms_delta) < 0.25, rms_delta

    after = analyze(y, F.SR)["metrics"]
    before = before["metrics"]
    assert abs(after["lufs_i"] - before["lufs_i"]) < 0.25
    assert abs(after["stereo_correlation"] - before["stereo_correlation"]) < 0.02
    # no stage with Nyquist below 22.05 kHz remains: 18-21 kHz must survive
    f, p0 = signal.welch(x.mean(axis=1), fs=F.SR, nperseg=8192)
    _, p1 = signal.welch(y.mean(axis=1), fs=F.SR, nperseg=8192)
    top = (f >= 18000) & (f <= 21000)
    drop = 10.0 * np.log10(max(float(np.mean(p0[top])), 1e-30)) - \
        10.0 * np.log10(max(float(np.mean(p1[top])), 1e-30))
    assert abs(drop) < 3.0, drop


def test_cycle_keeps_40k_stage_when_the_source_band_fits() -> None:
    x = F.base()
    _, info = dsp.sample_rate_cycle(
        x, F.SR, np.random.default_rng(F.SEED), content_bw_hz=17743.0,
    )
    assert info["chain_hz"] == [44100, 48000, 40000, 44100]
    assert info["skipped_hz"] == []


def test_cycle_skips_any_stage_that_would_cut_the_source_band() -> None:
    x = F.base()
    _, info = dsp.sample_rate_cycle(
        x, F.SR, np.random.default_rng(F.SEED),
        rates=(48000, 32000, 44100), content_bw_hz=17743.0,
    )
    assert info["chain_hz"] == [44100, 48000, 44100]
    assert info["skipped_hz"] == [32000]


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
    assert "44100 → 48000 → 44100 Hz" in step["detail"]
    assert "40000 Hz dilewati" in step["detail"]
    assert "TPDF" in step["detail"]
    assert y.shape == x.shape

    # when the source band fits under 20 kHz, the 40 kHz stop is kept
    low = F.hf_void()
    low_before = analyze(low, F.SR)
    _, low_actions = repair(low, F.SR, low_before, **base)
    low_step = next(a for a in low_actions if a["step"] == "sample_rate_cycle")
    assert "44100 → 48000 → 40000 → 44100 Hz" in low_step["detail"]
    assert "dilewati" not in low_step["detail"]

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


def test_fullband_mp3_export_needs_no_synthetic_hf_after_cycle(tmp_path) -> None:
    """The safe cycle must not cut the band or trigger an HF refill."""
    from aiclean.repair import repair_file

    src = tmp_path / "fullband.wav"
    audio.save(src, F.base(), F.SR)
    out = tmp_path / "out.mp3"
    result = repair_file(str(src), str(out), spectral=True, temporal=False,
                         dynamic=False, stereo=False, phase=False, warp=False)
    steps = [a["step"] for a in result["actions"]]
    assert "sample_rate_cycle" in steps, steps
    assert "spectral_bandwidth" not in steps, steps
    cycle = next(a for a in result["actions"] if a["step"] == "sample_rate_cycle")
    assert "44100 → 48000 → 44100 Hz" in cycle["detail"]
    assert "40000 Hz dilewati" in cycle["detail"]
    after = result["after"]
    ids = {f["id"] for f in after["findings"]}
    assert "lowpass" not in ids, ids
    assert after["metrics"]["effective_bandwidth_hz"] > 19000.0
    assert after["score"] <= result["before"]["score"]


def test_mild_top_rolloff_gets_no_lowpass_or_synthetic_refill(tmp_path) -> None:
    """17 kHz rolloff on MP3 192/320 stays inside the 3 kHz free zone."""
    from aiclean.repair import repair_file

    x = F.base()
    sos = signal.butter(8, 17000.0 / (F.SR / 2.0), btype="lowpass", output="sos")
    rolled = signal.sosfiltfilt(sos, x, axis=0)
    paths = {}
    deficits = []
    for bitrate in ("192k", "320k"):
        path = tmp_path / f"mild{bitrate[:-1]}.mp3"
        audio.save(path, rolled, F.SR, bitrate=bitrate)
        paths[bitrate] = path
        report = analyze_file(str(path))
        ids = {f["id"] for f in report["findings"]}
        assert "lowpass" not in ids, (path.name, ids)
        m = report["metrics"]
        deficit = m["codec_expected_bandwidth_hz"] - m["effective_bandwidth_hz"]
        assert deficit < 3000.0, (path.name, deficit)
        deficits.append(deficit)
    assert deficits[0] < deficits[1]

    src = paths["192k"]
    out = tmp_path / "mild.clean.mp3"
    result = repair_file(str(src), str(out), temporal=False, dynamic=False,
                         stereo=False, phase=False, warp=False)
    steps = [a["step"] for a in result["actions"]]
    assert "spectral_bandwidth" not in steps, steps
    cycle = next(a for a in result["actions"] if a["step"] == "sample_rate_cycle")
    assert "44100 → 48000 → 40000 → 44100 Hz" in cycle["detail"]
    after = result["after"]
    ids = {f["id"] for f in after["findings"]}
    assert "lowpass" not in ids, ids
    assert after["metrics"]["effective_bandwidth_hz"] > 17000.0


def test_heavy_lowpass_refill_is_synthetic_and_stops_at_target() -> None:
    x = F.hf_void()
    before = analyze(x, F.SR)
    assert "lowpass" in {f["id"] for f in before["findings"]}
    y, actions = repair(x, F.SR, before, temporal=False, dynamic=False,
                        stereo=False, phase=False, warp=False)
    step = next(a for a in actions if a["step"] == "spectral_bandwidth")
    assert step.get("synthetic") is True
    assert "sintetis" in step["detail"]
    after = analyze(y, F.SR)
    ids = {f["id"] for f in after["findings"]}
    assert "lowpass" not in ids, ids
    assert after["metrics"]["effective_bandwidth_hz"] > before["metrics"]["effective_bandwidth_hz"] + 1500.0
    # 20 kHz lossless reference - 3 kHz free zone + 250 Hz margin, not the top of the band
    assert step["after"] == pytest.approx(17250.0, abs=0.1)
