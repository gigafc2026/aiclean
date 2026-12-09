"""Regenerate tests/golden/processors.json from the current processors.

Run this only on purpose, when a processor change is intended:

    python tests/make_golden.py

The recorded numbers are what the suite compares against, so a diff here is the
review artifact for "what changed in the audio result".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_processors import ISOLATED, _run  # noqa: E402

KEYS = [
    "effective_bandwidth_hz", "hf_void_db", "digital_silence_ratio",
    "onset_cv", "grid_lock", "stereo_correlation", "crest_db",
    "true_peak_dbtp", "lufs_i",
]
TOLERANCES = {
    "effective_bandwidth_hz": 80.0,
    "hf_void_db": 1.0,
    "digital_silence_ratio": 0.003,
    "onset_cv": 0.002,
    "grid_lock": 0.02,
    "stereo_correlation": 0.01,
    "crest_db": 0.05,
    "true_peak_dbtp": 0.1,
    "lufs_i": 0.1,
    "score": 0.2,
}


def main() -> int:
    out: dict = {"_tolerances": TOLERANCES}
    for name in ISOLATED:
        before, _, actions, after = _run(name)
        out[name] = {
            "steps": [a["step"] for a in actions],
            "metrics": {k: after["metrics"][k] for k in KEYS},
            "score": after["score"],
            "generator_score": after["generator_score"],
        }
        print(f"{name}: {out[name]['metrics']}")
    path = Path(__file__).parent / "golden" / "processors.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
