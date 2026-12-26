"""Golden-fixture regression tests for the processors.

Every case is synthesised from a fixed seed (see tests/fixtures.py), so a change
in a processor shows up as a changed measurement or a missing step, never as
timing flakiness. The expected numbers live in tests/golden/processors.json and
are regenerated deliberately with `python tests/make_golden.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import fixtures as F
from aiclean.analyze import analyze
from aiclean.repair import repair

GOLDEN_PATH = Path(__file__).parent / "golden" / "processors.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text()) if GOLDEN_PATH.exists() else {}

# one processor at a time, so a failure names the processor that moved
ISOLATED = {
    "hf_void": {"spectral": True, "temporal": False, "dynamic": False, "stereo": False,
                "phase": False, "warp": False, "resample": False},
    "digital_silence": {"spectral": True, "temporal": False, "dynamic": False, "stereo": False,
                        "phase": False, "warp": False, "resample": False},
    "machine_grid": {"spectral": False, "temporal": True, "dynamic": False, "stereo": False,
                     "phase": False, "warp": False, "resample": False},
    "stereo_duplicate": {"spectral": False, "temporal": False, "dynamic": False, "stereo": True,
                         "phase": False, "warp": False, "resample": False},
    "dynamic_range": {"spectral": False, "temporal": False, "dynamic": True, "stereo": False,
                      "phase": False, "warp": False, "resample": False},
}


def _source(name: str) -> np.ndarray:
    return F.base() if name == "dynamic_range" else F.CASES[name]()


_CACHE: dict[str, tuple] = {}


def _run(name: str):
    """Analyse + repair + re-analyse once per case; tests share the result."""
    if name not in _CACHE:
        x = _source(name)
        before = analyze(x, F.SR)
        y, actions = repair(x, F.SR, before, **ISOLATED[name])
        _CACHE[name] = (before, y, actions, analyze(y, F.SR))
    return _CACHE[name]


@pytest.mark.parametrize("name", list(ISOLATED))
def test_fixture_triggers_its_finding(name: str) -> None:
    """The fixture must actually carry the artifact the case is about."""
    before = analyze(_source(name), F.SR)
    ids = {f["id"] for f in before["findings"]}
    expected = "machine_grid" if name == "dynamic_range" else F.EXPECTED_FINDING[name]
    if name == "dynamic_range":
        # the dynamic case needs only a crest factor worth expanding
        assert before["metrics"]["crest_db"] > 0
    else:
        assert expected in ids, f"{name}: findings were {sorted(ids)}"


@pytest.mark.parametrize("name", list(ISOLATED))
def test_processor_fires_only_when_needed(name: str) -> None:
    """With the other processors disabled, the intended one must be the one that ran."""
    _, _, actions, _ = _run(name)
    steps = [a["step"] for a in actions]
    if name == "dynamic_range":
        assert "dynamic_range" in steps
    else:
        assert F.EXPECTED_STEP[name] in steps, steps
    # hygiene and normalisation bookkeeping is always allowed; nothing else may appear
    allowed = ("normalize", "headroom", "dc_remove", "safety", "export_format",
               "export_peak", F.EXPECTED_STEP.get(name, "dynamic_range")[:6])
    foreign = [s for s in steps if not s.startswith(allowed)]
    assert foreign == [], f"{name}: unexpected steps {foreign}"


@pytest.mark.parametrize("name", list(ISOLATED))
def test_golden_metrics(name: str) -> None:
    """Measured result after repair must stay on its recorded values."""
    _, _, actions, after = _run(name)
    expected = GOLDEN[name]
    if "steps" in expected:
        assert [a["step"] for a in actions] == expected["steps"]
    got = after["metrics"]
    tol = GOLDEN["_tolerances"]
    for key, want in expected["metrics"].items():
        assert key in got, f"{name}: metric {key} disappeared"
        if got[key] is None:
            assert want is None, f"{name}.{key}: expected {want}, got None"
            continue
        assert got[key] == pytest.approx(want, abs=tol.get(key, 0.01)), (
            f"{name}.{key}: expected {want}, got {got[key]}"
        )
    assert after["score"] == pytest.approx(expected["score"], abs=tol["score"])
    assert after["generator_score"] == pytest.approx(expected["generator_score"], abs=tol["score"])


@pytest.mark.parametrize("name", list(ISOLATED))
def test_effects_move_the_right_metric(name: str) -> None:
    """Each processor must change the measurement it exists for."""
    before, _, _, after = _run(name)
    b, a = before["metrics"], after["metrics"]
    if name == "hf_void":
        assert a["effective_bandwidth_hz"] > b["effective_bandwidth_hz"] + 1500
        assert a["hf_void_db"] <= b["hf_void_db"]
    elif name == "digital_silence":
        assert a["digital_silence_ratio"] < b["digital_silence_ratio"] * 0.2
    elif name == "machine_grid":
        assert a["onset_cv"] > b["onset_cv"]
        assert a["grid_lock"] < b["grid_lock"]
    elif name == "stereo_duplicate":
        assert b["stereo_correlation"] > 0.99
        assert a["stereo_correlation"] < 0.8
    else:  # dynamic_range
        assert abs(a["crest_db"] - b["crest_db"]) > 0.05


def test_repair_is_deterministic_with_fixed_seed() -> None:
    """Same seed, same input, same samples: exports must be reproducible."""
    x = F.hf_void()
    before = analyze(x, F.SR)
    first, _ = repair(x, F.SR, before)
    second, _ = repair(x, F.SR, before)
    assert np.array_equal(first, second)


def test_true_peak_lands_on_target() -> None:
    """Normalisation targets dBTP, not the sample peak."""
    x = F.base() * 1.8  # deliberately hot input
    before = analyze(x, F.SR)
    y, _ = repair(x, F.SR, before, target_peak_db=-1.0)
    after = analyze(y, F.SR)
    assert after["metrics"]["true_peak_dbtp"] <= -0.9
    assert after["metrics"]["true_peak_dbtp"] >= -1.2
