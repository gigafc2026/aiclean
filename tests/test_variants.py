"""Realism presets: pitch, room tone, analogue bits and the variant batch.

The pitch helper must move the key without changing length, level or stereo
image. The room helper must add an exact lead-in/tail and fade to zero. The
batch command must produce distinct, valid, tagged MP3s without the gate
reverting the chain.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fixtures as F
from aiclean import audio, quality, variants
from aiclean.repair import repair_file

ROOT = Path(__file__).resolve().parent.parent


def _stereo_tone(seconds: float = 6.0, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(F.SR * seconds)) / F.SR
    l = np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(2.0 * np.pi * 660.0 * t)
    r = 0.8 * l + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)
    return np.stack([l, r], axis=1) * 0.3


def _peak_freq(x: np.ndarray) -> float:
    w = x[:, 0] * np.hanning(x.shape[0])
    f = np.fft.rfftfreq(x.shape[0], 1.0 / F.SR)
    return float(f[np.argmax(np.abs(np.fft.rfft(w))[10:]) + 10])


def test_pitch_moves_key_and_holds_level_and_image() -> None:
    x = _stereo_tone()
    y = variants.pitch(x, -8.0)
    assert abs(y.shape[0] - x.shape[0] * 2 ** (8 / 1200)) < 5
    assert _peak_freq(x) == pytest.approx(440.0, abs=0.3)
    assert _peak_freq(y) == pytest.approx(437.97, abs=0.6)
    rms = 20.0 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2)))
    assert abs(rms) < 0.1
    corr0 = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    corr1 = float(np.corrcoef(y[:, 0], y[:, 1])[0, 1])
    assert abs(corr1 - corr0) < 0.02


def test_pitch_up_and_down_are_symmetric() -> None:
    x = _stereo_tone()
    assert _peak_freq(variants.pitch(x, 8.0)) > 440.0
    assert _peak_freq(variants.pitch(x, -8.0)) < 440.0
    assert variants.pitch(x, 8.0).shape[0] < x.shape[0]
    assert variants.pitch(x, -8.0).shape[0] > x.shape[0]


def test_room_adds_exact_time_and_keeps_a_floor_at_both_ends() -> None:
    x = F.base()
    y = variants.room(x, np.random.default_rng(F.SEED), lead_s=0.5, tail_s=1.0)
    assert y.shape[0] == x.shape[0] + int(1.5 * F.SR)
    # lead-in starts at zero (fade), the tail ends on the bed, not on zero
    assert np.max(np.abs(y[:10])) < 1e-5
    assert np.max(np.abs(y[-5:])) > 1e-3
    # the bed runs under the body too: a silent body becomes audible
    silent = np.zeros_like(x)
    z = variants.room(silent, np.random.default_rng(F.SEED))
    mid = int(z.shape[0] / 2)
    assert np.sqrt(np.mean(z[mid:mid + 1000] ** 2)) > 1e-4
    # the body still starts where the lead-in ends
    a = int(0.5 * F.SR)
    assert np.corrcoef(y[a:a + 1000, 0], x[:1000, 0])[0, 1] > 0.99


def test_profiles_rotate_and_cap() -> None:
    assert variants.take("undetected", 0)["cents"] == -6.0
    assert variants.take("ablation", 0)["label"] != variants.take("ablation", 1)["label"]
    assert variants.take("ablation", 6) == variants.take("ablation", 0)
    assert variants.take("quality", 2)["cents"] == 0.0
    with pytest.raises(KeyError):
        variants.take("nope")


def test_undetected_preset_extends_and_tags_the_file(tmp_path) -> None:
    src = tmp_path / "in.mp3"
    out = tmp_path / "out.mp3"
    audio.save(src, F.base(), F.SR, bitrate="192k")
    result = repair_file(str(src), str(out), out_format="mp3",
                         preset="undetected", temporal=False, dynamic=False,
                         stereo=False, phase=False, resample=False)
    steps = [a["step"] for a in result["actions"]]
    assert "preset" in steps
    info = audio.probe(out)
    assert "mp3" in info.codec.lower()
    assert info.bitrate_kbps == pytest.approx(320.0, abs=1.0)
    assert info.duration_s > 6.0 + 2.0
    assert {"title", "date"} <= set(info.tags)
    assert "encoder" not in {k.lower() for k in info.tags}
    assert result["quality"]["band_deviation_weighted_db"] <= 0.8


def test_build_variants_makes_a_distinct_batch(tmp_path) -> None:
    src = tmp_path / "in.wav"
    audio.save(src, F.base(), F.SR)
    out = tmp_path / "batch"
    result = variants.build_variants(str(src), str(out), count=2, jobs=2)
    rows = result["variants"]
    assert len(rows) == 2
    assert [r["variant"] for r in rows] == [1, 2]
    assert rows[0]["file"] != rows[1]["file"]
    assert rows[0]["duration_s"] > 6.0 + 2.0
    for row in rows:
        p = Path(row["file"])
        assert p.is_file()
        assert audio.probe(p).bitrate_kbps == pytest.approx(320.0, abs=1.0)
        assert row["band_deviation_weighted_db"] <= 0.8


def test_build_variants_streams_each_finish(tmp_path) -> None:
    src = tmp_path / "in.wav"
    audio.save(src, F.base(), F.SR)
    seen: list[int] = []
    started: list[dict] = []
    result = variants.build_variants(
        str(src), str(tmp_path / "b"), count=2, jobs=1,
        on_start=started.append, on_done=lambda r: seen.append(r["variant"]))
    assert len(started) == 1 and started[0]["score"] >= 0.0
    assert seen == [1, 2]
    assert len(result["variants"]) == 2


def test_cli_exposes_preset_and_variants() -> None:
    from aiclean.cli import build_parser

    assert build_parser().parse_args(["repair", "x.mp3"]).preset == "quality"
    assert build_parser().parse_args(
        ["repair", "x.mp3", "--preset", "undetected"]).preset == "undetected"
    ns = build_parser().parse_args(["variants", "x.mp3", "--count", "2"])
    assert ns.count == 2 and ns.command == "variants"


def test_variants_cli_runs_end_to_end(tmp_path) -> None:
    src = tmp_path / "in.wav"
    audio.save(src, F.base(), F.SR)
    report = tmp_path / "v.json"
    proc = subprocess.run(
        [sys.executable, "-m", "aiclean", "variants", str(src),
         "-o", str(tmp_path / "b"), "--count", "1", "--json", str(report)],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    data = json.loads(report.read_text())
    assert len(data["variants"]) == 1
    assert Path(data["variants"][0]["file"]).is_file()


def test_structure_helpers_preserve_validity() -> None:
    x = F.base()
    rng = np.random.default_rng(F.SEED)
    y = variants.reverb(x, F.SR)
    assert y.shape == x.shape and np.max(np.abs(y)) < 1.0
    y = variants.false_ending(x, F.SR, rng)
    assert y.shape[0] == x.shape[0] + int(0.6 * F.SR)
    y = variants.mid_cut(x, F.SR, 1.0, 1.5)
    assert y.shape[0] < x.shape[0]
    y = variants.cold_start(x, F.SR, start_s=0.5, fade_s=0.1)
    assert 0 < y.shape[0] < x.shape[0]
    assert np.max(np.abs(y)) < 1.0


def test_quality_measure_survives_silence() -> None:
    x = np.zeros((F.SR, 2))
    m = quality.measure(x, F.SR)
    assert m["lufs"] == -70.0
    assert quality.compare(x, x, F.SR)["band_deviation_weighted_db"] == 0.0
