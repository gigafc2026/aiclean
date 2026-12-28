"""Stem remix helpers: load, rebalance, retune, mute and remix. """

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import fixtures as F
from aiclean import audio, remix, variants


def _stems(tmp_path) -> str:
    folder = tmp_path / "stems"
    folder.mkdir()
    for key in remix.STEM_KEYS:
        audio.save(folder / f"{key}.wav", 0.5 * F.base(seed=11 + len(key)),
                   F.SR)
    return str(folder)


def _two_stems(tmp_path) -> str:
    folder = tmp_path / "stems2"
    folder.mkdir()
    audio.save(folder / "vocals.wav", 0.5 * F.base(seed=3), F.SR)
    audio.save(folder / "no_vocals.wav", 0.5 * F.base(seed=5), F.SR)
    return str(folder)


def test_load_two_stems_maps_music(tmp_path) -> None:
    stems = remix.load_stems(_two_stems(tmp_path))
    assert set(stems) == {"vocals", "music"}


def test_remix_two_stems_with_music_gain(tmp_path) -> None:
    stems = remix.load_stems(_two_stems(tmp_path))
    y = remix.remix_stems(stems, F.SR, np.random.default_rng(1),
                          {"vocals": 4.0, "music": 2.0}, vocal_reverb_db=-6.0,
                          vocal_cents=-4.0)
    assert y.shape[0] == stems["vocals"].shape[0]
    assert np.max(np.abs(y)) > 0


def test_load_stems_finds_all_four(tmp_path) -> None:
    stems = remix.load_stems(_stems(tmp_path))
    assert set(stems) == set(remix.STEM_KEYS)
    n = {k: v.shape[0] for k, v in stems.items()}
    assert len(set(n.values())) == 1


def test_remix_preserves_length_and_mutes_drums(tmp_path) -> None:
    stems = remix.load_stems(_stems(tmp_path))
    n = stems["drums"].shape[0]
    y = remix.remix_stems(stems, F.SR, np.random.default_rng(1), {},
                          mute_drums=[(0.5, 0.5)])
    assert y.shape[0] == n
    # the muted window is silent in the mix unless other stems bleed there
    a, b = int(0.55 * F.SR), int(0.95 * F.SR)
    drums_off = remix.remix_stems(
        {k: (v if k != "drums" else np.zeros_like(v)) for k, v in stems.items()},
        F.SR, np.random.default_rng(1), {})
    assert np.sqrt(np.mean(y[a:b] ** 2)) >= np.sqrt(np.mean(drums_off[a:b] ** 2)) - 1e-9


def test_vocal_pitch_keeps_time_and_moves_the_key() -> None:
    x = 0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(F.SR * 4) / F.SR)[:, None]
    y = remix.vocal_pitch(x, -8.0)
    assert y.shape == x.shape
    w = y[:, 0] * np.hanning(y.shape[0])
    f = np.fft.rfftfreq(y.shape[0], 1.0 / F.SR)
    peak = float(f[np.argmax(np.abs(np.fft.rfft(w))[10:]) + 10])
    assert peak == pytest.approx(437.97, abs=0.6)


def test_run_remix_ships_a_valid_mp3(tmp_path) -> None:
    out = tmp_path / "remix.mp3"
    result = remix.run_remix(_stems(tmp_path), str(out),
                             gains={"vocals": 1.0, "bass": 0.5})
    assert Path(out).is_file()
    info = audio.probe(out)
    assert "mp3" in info.codec.lower()
    assert info.bitrate_kbps == pytest.approx(320.0, abs=1.0)
    assert result["quality"]["band_deviation_weighted_db"] <= 0.8
    assert result["remix"]["gains"] == {"vocals": 1.0, "bass": 0.5}
