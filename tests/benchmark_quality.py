"""End-to-end quality benchmark on a synthetic AI-like track.

Builds a 20 s track with the artifacts an AI render commonly carries (12 kHz
brickwall, machine-perfect click grid, near-duplicate stereo, a watermark tone,
a digital-silence block, clipping and a dead noise floor), keeps the clean
full-band version as ground truth, and encodes the degraded version to MP3
192 kb/s. Both HF-fill methods are then run through the whole chain and the
shipped files are measured against ground truth.

    python tests/benchmark_quality.py

Numbers are printed and written to out/benchmark.json. Lower band deviation is
better; wet output bandwidth should approach the 20 kHz ground truth.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiclean import audio, quality  # noqa: E402
from aiclean.analyze import analyze_file  # noqa: E402
from aiclean.repair import repair_file  # noqa: E402

SR = 44100
DUR = 20.0
OUT = ROOT / "out"


def _tone(freqs, amps, t, rng):
    out = np.zeros_like(t)
    for f, a in zip(freqs, amps):
        out += a * np.sin(2.0 * np.pi * f * t + rng.uniform(0, 2.0 * np.pi))
    return out


def build() -> tuple[np.ndarray, np.ndarray]:
    """Return (ground truth, degraded take) as stereo float arrays."""
    rng = np.random.default_rng(11)
    n = int(SR * DUR)
    t = np.arange(n) / SR
    beat = 0.25
    env = 0.45 + 0.55 * np.sin(2.0 * np.pi * 0.5 * t) ** 2

    # musical bed: bass + chord, harmonics holding up to ~8 kHz
    left = _tone((55, 110, 165, 220, 330, 440, 660, 880, 1320, 1760, 2640, 3520,
                  5280, 7040),
                 (0.55, 0.40, 0.22, 0.18, 0.14, 0.12, 0.09, 0.075, 0.055, 0.04,
                  0.03, 0.022, 0.014, 0.010), t, rng) * env
    other = _tone((277, 554, 1108, 1662, 2216, 3324),
                  (0.14, 0.10, 0.05, 0.032, 0.022, 0.014), t, rng) * env

    # kick + click on a machine-perfect 0.25 s grid
    click_len = int(0.06 * SR)
    ct = np.arange(click_len) / SR
    kick = 0.55 * np.sin(2.0 * np.pi * 52.0 * ct) * np.exp(-ct * 30.0)
    tick = 0.18 * np.sin(2.0 * np.pi * 1250.0 * ct) * np.exp(-ct * 80.0)
    for start in range(0, n - click_len, int(beat * SR)):
        left[start:start + click_len] += kick + tick
        other[start:start + click_len] += 0.8 * kick + 0.6 * tick

    # broadband air for the ground truth top octave
    pink = signal.lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                          [1.0, -2.494956002, 2.017265875, -0.522189400],
                          rng.standard_normal(n))
    air = signal.sosfiltfilt(signal.butter(4, 6000.0 / (SR / 2.0),
                                           btype="highpass", output="sos"), pink)
    air /= max(1e-12, float(np.sqrt(np.mean(air ** 2))))

    # near-duplicate stereo (corr ~0.99), tiny level and HF differences
    right = 0.93 * left + 0.35 * other
    left = left + other + 0.012 * air
    right = right + 0.010 * np.roll(air, 311)
    stereo = np.stack([left, right], axis=1)

    # watermark tone that survives everything
    wm = (0.004 * np.sin(2.0 * np.pi * 9415.0 * t + 0.3))[:, None]
    stereo += wm

    gt = stereo / (np.max(np.abs(stereo)) * 1.35)

    # degraded take: heavy lowpass, digital silence, dead floor, clipping
    sos = signal.butter(10, 12000.0 / (SR / 2.0), btype="lowpass", output="sos")
    bad = signal.sosfiltfilt(sos, gt, axis=0)
    a, b = int(9.0 * SR), int(9.7 * SR)
    bad[a:b, :] = 0.0
    bad = bad * 1.9
    bad = np.clip(bad, -0.999, 0.999)
    return gt, bad


def lsd(gt: np.ndarray, out: np.ndarray, lo: float = 100.0,
        hi: float = 16000.0, floor_rel: float = 25.0) -> float:
    """Log-spectral distance on 1/6-octave bands above a relative floor.

    ``floor_rel`` of 25 dB keeps program bands only; 100 dB keeps every band,
    which the HF figure needs because the refilled octave sits far below the
    bass.
    """
    f0, l0 = quality.band_levels(gt, SR)
    f1, l1 = quality.band_levels(out, SR)
    n = min(l0.size, l1.size)
    l0, l1, f0 = l0[:n], l1[:n], f0[:n]
    l1 = l1 - (20 * np.log10(max(float(np.sqrt(np.mean(out ** 2))), 1e-12))
               - 20 * np.log10(max(float(np.sqrt(np.mean(gt ** 2))), 1e-12)))
    keep = (l0 >= float(np.max(l0)) - floor_rel) & (f0 >= lo) & (f0 <= hi)
    return float(np.sqrt(np.mean((l1[keep] - l0[keep]) ** 2))) if keep.any() else 0.0


def main() -> int:
    OUT.mkdir(exist_ok=True)
    gt, bad = build()
    gt_path = OUT / "benchmark-truth.wav"
    src_path = OUT / "benchmark-source.mp3"
    audio.save(gt_path, gt, SR)
    audio.save(src_path, bad, SR, bitrate="192k")

    before = analyze_file(str(src_path))
    print(f"SUMBER : skor {before['score']:.1f} / pola generatif "
          f"{before['generator_score']:.1f}, bandwidth "
          f"{before['metrics']['effective_bandwidth_hz']:.0f} Hz")
    print(f"TEMUAN : {', '.join(f['id'] for f in before['findings']) or 'tidak ada'}")
    bad_y, bad_sr, _ = audio.load(src_path)
    ref = quality.compare(gt, bad_y, bad_sr)
    ref_hf = lsd(gt, bad_y, 12500.0, 16500.0, floor_rel=100.0)
    print(f"SEBELUM: LSD {lsd(gt, bad_y):.2f} dB (HF {ref_hf:.2f}) · band max "
          f"{ref['band_deviation_max_db']:.2f} dB · berbobot "
          f"{ref['band_deviation_weighted_db']:.2f} dB · bandwidth "
          f"{ref['bandwidth_output_hz']:.0f} Hz · korelasi HF "
          f"{ref['hf_envelope_correlation']}")

    rows = []
    for method in ("waveshape", "hybrid"):
        dst = OUT / f"benchmark-{method}.master.wav"
        dst_mp3 = OUT / f"benchmark-{method}.mp3"
        t0 = time.perf_counter()
        repair_file(str(src_path), str(dst), out_format="wav24",
                    hf_method=method)
        elapsed = time.perf_counter() - t0
        y, ysr, _ = audio.load(dst)
        q = quality.compare(gt, y, ysr)
        row = {
            "method": method,
            "lsd_full_db": round(lsd(gt, y), 2),
            "lsd_hf_db": round(lsd(gt, y, 12500.0, 16500.0, floor_rel=100.0), 2),
            "band_deviation_max_db": q["band_deviation_max_db"],
            "band_deviation_weighted_db": q["band_deviation_weighted_db"],
            "bandwidth_hz": q["bandwidth_output_hz"],
            "hf_envelope_correlation": q["hf_envelope_correlation"],
            "score": analyze_file(str(dst))["score"],
            "seconds": round(elapsed, 1),
        }
        # ship the same take as the distribution format too
        repair_file(str(src_path), str(dst_mp3), out_format="mp3", hf_method=method)
        print(f"{method:9}: LSD {row['lsd_full_db']:.2f} dB (HF "
              f"{row['lsd_hf_db']:.2f}) · band max "
              f"{row['band_deviation_max_db']:.2f} dB · berbobot "
              f"{row['band_deviation_weighted_db']:.2f} dB · bandwidth "
              f"{row['bandwidth_hz']:.0f} Hz · korelasi HF "
              f"{row['hf_envelope_correlation']} · skor {row['score']:.1f} · "
              f"{row['seconds']:.0f} s")
        rows.append(row)

    (OUT / "benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"JSON  : {OUT / 'benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
