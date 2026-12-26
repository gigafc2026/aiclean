"""`--skip` must switch a feature off, not merely relabel the output.

Two levels are covered: the engine keyword (what the GUI checkboxes pass) and the
CLI flag, including the sub-switches `extend` and `room-tone` that only disable
part of the spectral processor.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fixtures as F
from aiclean import audio
from aiclean.analyze import analyze
from aiclean.repair import repair

ROOT = Path(__file__).resolve().parent.parent

ALL_OFF = {"spectral": False, "temporal": False, "dynamic": False, "stereo": False,
           "phase": False, "warp": False, "resample": False}

# feature -> (fixture, step that the feature produces)
FEATURE_CASES = {
    "spectral": ("hf_void", "spectral_bandwidth"),
    "temporal": ("machine_grid", "temporal_shift"),
    "dynamic": ("dynamic_range", "dynamic_range"),
    "stereo": ("stereo_duplicate", "stereo_field"),
    "warp": ("dynamic_range", "micro_warp"),
    "resample": ("dynamic_range", "sample_rate_cycle"),
}


def _src(name: str) -> np.ndarray:
    return F.base() if name == "dynamic_range" else F.CASES[name]()


def _steps(x: np.ndarray, **opts) -> list[str]:
    before = analyze(x, F.SR)
    _, actions = repair(x, F.SR, before, **opts)
    return [a["step"] for a in actions]


@pytest.mark.parametrize("feature", list(FEATURE_CASES))
def test_skip_disables_that_feature(feature: str) -> None:
    fixture, step = FEATURE_CASES[feature]
    x = _src(fixture)

    on = _steps(x, **{**ALL_OFF, feature: True})
    assert step in on, f"{feature} did not run when enabled: {on}"

    off = _steps(x, **ALL_OFF)
    assert step not in off, f"{feature} still ran with --skip: {off}"


def test_skip_leaves_samples_untouched_by_that_feature() -> None:
    """Skipping spectral must leave the HF band exactly as it was."""
    x = F.hf_void()
    before = analyze(x, F.SR)
    y, _ = repair(x, F.SR, before, **ALL_OFF)
    # no spectral extension: nothing may be added above the original cutoff
    after = analyze(y, F.SR)
    assert after["metrics"]["effective_bandwidth_hz"] <= (
        before["metrics"]["effective_bandwidth_hz"] + 50
    )


def test_skip_extend_only_disables_bandwidth_extension() -> None:
    x = F.hf_void()
    steps = _steps(x, **{**ALL_OFF, "spectral": True, "extend": False})
    assert "spectral_bandwidth" not in steps


def test_skip_room_tone_only_disables_room_tone() -> None:
    x = F.digital_silence()
    steps = _steps(x, **{**ALL_OFF, "spectral": True, "room_tone": False})
    assert "spectral_room_tone" not in steps


def _tagged_mp3(dst: Path) -> Path:
    """An MP3 with real container tags, written with ffmpeg (-c copy)."""
    plain = dst.with_name("plain-" + dst.name)
    audio.save(plain, F.base(), F.SR, bitrate="320k")
    subprocess.run(
        [audio.ffmpeg_bin(), "-y", "-v", "error", "-i", str(plain),
         "-c", "copy", "-metadata", "artist=Test Artist",
         "-metadata", "title=Fixture", str(dst)],
        check=True,
    )
    assert audio.probe(dst).tags, "tagging the fixture failed"
    return dst


def test_skip_metadata_drops_the_sanitize_step(tmp_path: Path) -> None:
    """`metadata=False` means the chain never runs the sanitize pass."""
    from aiclean.repair import repair_file

    tagged = _tagged_mp3(tmp_path / "tagged.mp3")
    out = tmp_path / "out.mp3"
    result = repair_file(str(tagged), str(out), out_format="mp3", metadata=False,
                         spectral=False, temporal=False, dynamic=False, stereo=False)
    steps = [a["step"] for a in result["actions"]]
    assert "metadata" not in steps, steps


def test_strip_all_metadata_clears_tags(tmp_path: Path) -> None:
    """The sanitizer itself: tags exist before, none after."""
    tagged = _tagged_mp3(tmp_path / "tagged2.mp3")
    dropped = audio.strip_all_metadata(str(tagged))
    assert dropped, "no tags were reported as dropped"
    assert audio.probe(tagged).tags == {}


@pytest.mark.parametrize("flag,forbidden", [
    ("temporal", "temporal_shift"),
    ("spectral", "spectral_bandwidth"),
    ("stereo", "stereo_field"),
    ("dynamic", "dynamic_range"),
    ("phase", "phase_decorrelate"),
    ("warp", "micro_warp"),
    ("resample", "sample_rate_cycle"),
])
def test_cli_skip_flag(tmp_path: Path, flag: str, forbidden: str) -> None:
    """`--skip X` must be visible in the JSON the CLI writes."""
    fixture = {"spectral": "hf_void", "temporal": "machine_grid",
               "stereo": "stereo_duplicate", "dynamic": "dynamic_range",
               "phase": "dynamic_range", "warp": "dynamic_range",
               "resample": "dynamic_range"}[flag]
    src = tmp_path / "in.wav"
    audio.save(src, _src(fixture), F.SR)
    report = tmp_path / "out.json"
    cmd = [sys.executable, "-m", "aiclean", "repair", str(src),
           "--format", "wav16", "--skip", flag, "--json", str(report)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    steps = [a["step"] for a in json.loads(report.read_text())["actions"]]
    assert forbidden not in steps, steps


def test_cli_skip_room_tone_alias(tmp_path: Path) -> None:
    """The CLI's hyphenated name must reach the engine's `room_tone` key."""
    src = tmp_path / "silence.wav"
    audio.save(src, F.digital_silence(), F.SR)
    report = tmp_path / "out.json"
    cmd = [sys.executable, "-m", "aiclean", "repair", str(src),
           "--format", "wav16", "--skip", "room-tone", "--json", str(report)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    steps = [a["step"] for a in json.loads(report.read_text())["actions"]]
    assert "spectral_room_tone" not in steps, steps
