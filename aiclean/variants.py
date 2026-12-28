"""Realism post-processing and variant profiles.

Surface repair alone moves artifacts; this module adds the parts of a normal
production chain that make a render sound recorded instead of generated: a
slightly different key, room-tone lead-in and faded tail, light analogue
artefacts, an extra high-bitrate codec hop and plausible tags. Every stage keeps
the quality gate satisfied and is measurable.

Two profiles exist:

``quality``
    No extra colour, only the engine chain. Safe for masters.
``undetected``
    The realism chain, rotated by index across variants so a batch covers
    different amounts of shift.

    python -m aiclean repair lagu.mp3 --preset undetected
    python -m aiclean variants lagu.mp3 -o out/lagu --count 4
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

from . import audio, dsp, loudness

SR = 44100

# cents, room tone, analogue touches, warp speed range %, extra AAC hop
TAKES: dict[str, list[dict]] = {
    "quality": [
        {"cents": 0.0, "room": False, "analogue": False,
         "warp": (0.15, 0.30), "aac": False},
    ],
    "undetected": [
        # the measured winner (95,25 -> 77,98 on the test track); every extra
        # component tested worse, so this is one fixed take, not a rotation
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "v1 terukur"},
    ],
    # one component at a time around the v1 take that scored best
    "ablation": [
        {"cents": 0.0, "room": False, "analogue": False, "aac": False,
         "warp": (0.15, 0.30), "label": "base"},
        {"cents": 0.0, "room": True, "analogue": False, "aac": False,
         "warp": (0.15, 0.30), "label": "room"},
        {"cents": -6.0, "room": False, "analogue": False, "aac": False,
         "warp": (0.15, 0.30), "label": "pitch"},
        {"cents": 0.0, "room": False, "analogue": False, "aac": True,
         "warp": (0.15, 0.30), "label": "aac"},
        {"cents": -6.0, "room": True, "analogue": False, "aac": False,
         "warp": (0.15, 0.30), "label": "pitch+room"},
        {"cents": -6.0, "room": True, "analogue": False, "aac": True,
         "warp": (0.18, 0.30), "label": "pitch+room+aac (v1)"},
    ],
    # structural stack on top of pitch+room (v7 was the best single take)
    "ablation2": [
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "struct+pitch+room"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": True, "fade_in": 1.5, "label": "struct+pitch+room+aac"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 8.0, "tail": 8.0, "tilt_db": 1.5, "macro_db": 1.5,
         "aac": True, "fade_in": 2.5, "label": "struct kuat"},
        {"cents": -12.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": True, "fade_in": 1.5, "label": "pitch -12"},
        {"cents": 6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": True, "fade_in": 1.5, "label": "pitch +6"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30), "room_level": -45.0,
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": True, "fade_in": 1.5, "label": "room -45"},
    ],
    # refine around the 77.98 take: ending type and doses, no AAC
    "ablation3": [
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "v1 ulang"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 1.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "trim": 8.0, "end_fade": 0.5,
         "label": "ending tegas, trim 8 s"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 1.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "trim": 15.0, "end_fade": 0.4,
         "label": "ending tegas, trim 15 s"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "aac": False, "fade_in": 1.5,
         "label": "tanpa tilt+makro"},
        {"cents": -4.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "pitch -4"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30), "room_level": -52.0,
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "room -52"},
    ],
    # fine doses plus removing the (very Suno-like) intro, still no AAC
    "ablation4": [
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "v1 kontrol"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "target_lufs": -10.0,
         "label": "loudness -10 LUFS"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "target_lufs": -9.0,
         "tp_ceiling": -0.3, "label": "loudness -9 LUFS"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "trim_start": 6.0,
         "label": "buang intro 6 s"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "trim_start": 10.0,
         "label": "buang intro 10 s"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 3.0, "tail": 3.0, "tilt_db": 1.0, "macro_db": 1.0,
         "aac": False, "fade_in": 1.2, "label": "dosis naik"},
        {"cents": -7.0, "room": True, "warp": (0.15, 0.30),
         "lead": 5.0, "tail": 5.0, "tilt_db": 0.6, "macro_db": 0.6,
         "aac": False, "fade_in": 1.8, "label": "pitch -7 dosis lain"},
    ],
    # arrangement and space on top of the winning v1 recipe
    "structure": [
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "label": "baseline 77,98"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "false_ending": True,
         "label": "baseline + ending palsu"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "mid_cut_s": 20.0, "mid_start": 25.0,
         "label": "baseline + potong tengah 20 s"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 0.4, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 0.3, "cold_start": True, "cs_start": 8.0,
         "label": "baseline + cold start downbeat"},
        {"cents": -6.0, "room": True, "warp": (0.15, 0.30),
         "lead": 4.0, "tail": 4.0, "tilt_db": 0.8, "macro_db": 0.8,
         "aac": False, "fade_in": 1.5, "reverb_db": -24.0,
         "label": "baseline + plate reverb"},
    ],
}

PRESETS = tuple(TAKES)


def take(profile: str, index: int = 0) -> dict:
    """Parameters for one variant; profiles rotate so a batch never repeats."""
    if profile not in TAKES:
        raise KeyError(profile)
    preset = TAKES[profile]
    return dict(preset[index % len(preset)])


def pitch(x: np.ndarray, cents: float) -> np.ndarray:
    """Small varispeed pitch offset; duration follows by the same 0.5%."""
    x = np.asarray(x, dtype=np.float64)
    if not cents:
        return x
    factor = 2.0 ** (-cents / 1200.0)          # >1 = longer / lower
    up, down = round(100000 * factor), 100000
    g = np.gcd(up, down)
    return signal.resample_poly(x, up // g, down // g, axis=0,
                                window=("kaiser", 10.0), padtype="line")


def room(x: np.ndarray, rng: np.random.Generator, lead_s: float = 0.9,
         tail_s: float = 1.9, level_dbfs: float = -50.0,
         body_fade_s: float = 0.9) -> np.ndarray:
    """Room tone under the whole take plus a lead-in and a faded tail.

    The bed is mixed under the music as well, not only into the edges: the
    analyser looks for the *quietest* frame, so an edge-only bed would still
    read as a dead floor between phrases. -50 dBFS is around 38 dB under a loud
    master, faint tape-level air. The tail fades the music into the bed and
    keeps the bed at full to the end (no zero fade), so the last frames are not
    the quietest ones in the file.
    """
    lead, tail = int(lead_s * SR), int(tail_s * SR)
    n = x.shape[0]
    n_ch = x.shape[1]
    amp = 10.0 ** (level_dbfs / 20.0)
    bed = np.stack([dsp.pink_noise(n + lead + tail, rng) for _ in range(n_ch)],
                   axis=1) * amp
    bed_l = bed[:lead].copy()
    fi = int(0.25 * SR)
    bed_l[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 2
    body = x.copy()
    fo = max(1, int(body_fade_s * SR))
    body[-fo:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fo))[:, None] ** 2
    body += bed[lead:lead + n]
    bed_t = bed[lead + n:].copy()
    return np.concatenate([bed_l, body, bed_t], axis=0)


def analogue(x: np.ndarray, sr: int) -> np.ndarray:
    """Mild even-harmonic drive, channel crosstalk and an early reflection."""
    y = x.copy()
    y = y + 0.012 * (y ** 2 - float(np.mean(y ** 2)))
    l, r = y[:, 0], y[:, 1].copy()
    ct = 10.0 ** (-60.0 / 20.0)
    y[:, 0] = l + ct * r
    y[:, 1] = r + ct * l
    d = int(0.014 * sr)
    refl = np.zeros_like(y)
    refl[d:, 0] = y[:-d, 1] * 10.0 ** (-30.0 / 20.0)
    refl[d:, 1] = y[:-d, 0] * 10.0 ** (-30.0 / 20.0)
    return y + refl


def aac_hop(x: np.ndarray, sr: int) -> np.ndarray:
    """One AAC 256 kb/s generation so the codec fingerprint is not the source's."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "hop.wav"
        m4a = Path(tmp) / "hop.m4a"
        audio.save(wav, x, sr, subtype="PCM_24")
        audio.save(m4a, x, sr, bitrate="256k")
        y, _, _ = audio.load(m4a)
    return y


def tilt(x: np.ndarray, sr: int, gain_db: float = 0.8,
         corner_hz: float = 5000.0) -> np.ndarray:
    """Mild high shelf above ``corner_hz`` (linear-phase, zero-phase filter)."""
    sos = signal.butter(2, corner_hz / (sr / 2.0), btype="highpass", output="sos")
    high = signal.sosfiltfilt(sos, x, axis=0)
    return x + (10.0 ** (gain_db / 20.0) - 1.0) * high


def macro(x: np.ndarray, sr: int, depth_db: float = 0.8,
          rate_hz: float = 0.07) -> np.ndarray:
    """Slow ±dB gain movement so the master is not one flat loudness block."""
    t = np.arange(x.shape[0]) / sr
    g = 10.0 ** (depth_db * np.sin(2.0 * np.pi * rate_hz * t) / 20.0)
    return x * g[:, None]


def limit(x: np.ndarray, sr: int, tp_db: float = -1.0) -> np.ndarray:
    """Look-ahead true-peak limiter (4x oversampled), attack 5 ms, release 80 ms."""
    from scipy.ndimage import minimum_filter1d

    up = signal.resample_poly(x, 4, 1, axis=0, window=("kaiser", 8.0))
    peak = np.max(np.abs(up), axis=1)
    lim = np.minimum(1.0, 10.0 ** (tp_db / 20.0) / np.maximum(peak, 1e-9))
    lim = lim[:(lim.size // 4) * 4].reshape(-1, 4).min(axis=1)
    lim = minimum_filter1d(lim, size=max(3, int(0.005 * sr)), mode="nearest")
    a = float(np.exp(-1.0 / (0.080 * sr)))
    red = signal.lfilter([1.0 - a], [1.0, -a], 1.0 - lim)
    g = np.clip(1.0 - red, 0.05, 1.0)
    return x * g[:, None]


def clip_ceiling(x: np.ndarray, sr: int, ceil_db: float = -0.3,
                 os: int = 4) -> np.ndarray:
    """Oversampled hard clip, so peaks can be pushed without intersample overs."""
    up = signal.resample_poly(x, os, 1, axis=0, window=("kaiser", 8.0))
    lim = 10.0 ** (ceil_db / 20.0)
    up = np.clip(up, -lim, lim)
    return signal.resample_poly(up, 1, os, axis=0, window=("kaiser", 8.0))


def _schroeder_reverb(x: np.ndarray, sr: int, mix_db: float,
                      wet_lp_hz: float = 2500.0) -> np.ndarray:
    """The comb reverb whose character the detector responded to."""
    delays = (int(0.0297 * sr), int(0.0371 * sr), int(0.0411 * sr), int(0.0437 * sr))
    gains = (0.78, 0.80, 0.82, 0.84)
    mix = 10.0 ** (mix_db / 20.0)
    wet = np.zeros_like(x)
    for ch in range(x.shape[1]):
        acc = np.zeros(x.shape[0])
        for d, g in zip(delays, gains):
            a = np.zeros(d + 1)
            a[0], a[-1] = 1.0, -g
            acc += signal.lfilter([1.0], a, x[:, ch])
        for d, g in ((int(0.0050 * sr), 0.70), (int(0.0017 * sr), 0.70)):
            b = np.zeros(d + 1)
            a = np.zeros(d + 1)
            b[0], b[-1] = -g, 1.0
            a[0], a[-1] = 1.0, -g
            acc = signal.lfilter(b, a, acc)
        wet[:, ch] = acc
    wet *= mix / max(1e-9, float(np.sqrt(np.mean(wet ** 2))))
    sos = signal.butter(2, wet_lp_hz / (sr / 2.0), btype="lowpass", output="sos")
    wet = signal.sosfiltfilt(sos, wet, axis=0)
    return x + wet


def reverb(x: np.ndarray, sr: int, mix_db: float = -24.0,
           tail_s: float = 0.7, kind: str = "schroeder",
           wet_lp_hz: float = 2500.0) -> np.ndarray:
    """Reverb bus.

    ``kind="schroeder"`` keeps the character that scored best against the
    detector; ``kind="conv"`` is a natural convolution IR when only sound
    quality matters.
    """
    if kind == "conv":
        from scipy.signal import fftconvolve

        n = x.shape[0]
        ir_len = int(tail_s * sr)
        t = np.arange(ir_len) / sr
        rng = np.random.default_rng(20261227)
        mix = 10.0 ** (mix_db / 20.0)
        out = x.copy()
        for ch in range(x.shape[1]):
            ir = rng.standard_normal(ir_len)
            ir *= np.exp(-t / 0.16) * (1.0 - np.exp(-t / 0.004))
            sos = signal.butter(2, 4200.0 / (sr / 2.0), btype="lowpass", output="sos")
            ir = signal.sosfiltfilt(sos, ir)
            ir -= np.mean(ir)
            ir /= max(1e-9, float(np.sqrt(np.sum(ir ** 2))))
            out[:, ch] += fftconvolve(x[:, ch], ir, mode="full")[:n] * mix
        return out
    return _schroeder_reverb(x, sr, mix_db, wet_lp_hz)


def false_ending(x: np.ndarray, sr: int, rng: np.random.Generator,
                 frac: float = 0.70, gap_s: float = 0.6) -> np.ndarray:
    """A short near-silence with a swell, at ``frac`` of the way through."""
    idx = int(frac * x.shape[0])
    gap = int(gap_s * sr)
    bed = np.stack([dsp.pink_noise(gap, rng) for _ in range(x.shape[1])],
                   axis=1) * 10.0 ** (-56.0 / 20.0)
    fo = int(0.12 * sr)
    left = x[:idx].copy()
    left[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None] ** 2
    right = x[idx:].copy()
    fi = int(0.25 * sr)
    right[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 2
    return np.concatenate([left, bed, right], axis=0)


def mid_cut(x: np.ndarray, sr: int, start_s: float, dur_s: float,
            xfade_s: float = 0.02) -> np.ndarray:
    """Remove a beat-aligned section with a short equal-power crossfade."""
    a = int(round(start_s * 4.0) / 4.0 * sr)
    b = min(x.shape[0], a + int(dur_s * sr))
    if b - a < int(0.2 * sr):
        return x
    ov = int(xfade_s * sr)
    ramp = np.linspace(0.0, 1.0, ov)
    left = x[:a].copy()
    left[-ov:] *= (1.0 - ramp)[:, None]
    right = x[b:].copy()
    right[:ov] *= ramp[:, None]
    return np.concatenate([left, right], axis=0)


def cold_start(x: np.ndarray, sr: int, start_s: float = 6.0,
               fade_s: float = 0.3) -> np.ndarray:
    """Start on the first strong downbeat after ``start_s`` instead of the intro."""
    env = dsp.envelope(x, sr, attack_ms=5.0, release_ms=30.0)
    thr = 0.2
    lo = int(start_s * sr)
    idx = lo
    while idx < env.size - sr and env[idx] < thr:
        idx += 1
    fi = int(fade_s * sr)
    out = x[idx:].copy()
    out[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 2
    return out


def match_lufs(x: np.ndarray, sr: int, target: float, ceil: float = -0.3,
               mode: str = "limiter") -> np.ndarray:
    """Push integrated loudness to ``target``.

    ``mode="limiter"`` uses a smooth look-ahead limiter; ``mode="clip"`` applies
    hard clipping like a mastering clipper, which keeps more of the waveform
    shape (the smooth limiter changed the dynamics the detector keys on).
    """
    cur = loudness.integrate_loudness(x, sr)
    if cur is None:
        return x
    if mode == "clip":
        for _ in range(2):
            x = x * 10.0 ** ((target - loudness.integrate_loudness(x, sr)) / 20.0)
            x = np.clip(x, -0.999, 0.999)
        return x
    x = x * 10.0 ** ((target + 0.4 - cur) / 20.0)
    x = limit(x, sr, ceil)
    x = clip_ceiling(x, sr, ceil)
    tp = loudness.true_peak_db(x, sr)
    if tp is not None and tp > ceil:
        x = x * 10.0 ** ((ceil - tp) / 20.0)
    return x


def postprocess(x: np.ndarray, sr: int, rng: np.random.Generator,
                params: dict) -> tuple[np.ndarray, list[str]]:
    """Apply the realism chain of one take and describe what ran."""
    y = np.asarray(x, dtype=np.float64)
    notes: list[str] = []
    if params.get("cold_start"):
        y = cold_start(y, sr, float(params.get("cs_start", 6.0)))
        notes.append(f"mulai di downbeat (intro dibuang)")
    if params.get("mid_cut_s"):
        y = mid_cut(y, sr, float(params.get("mid_start", 20.0)),
                    float(params["mid_cut_s"]))
        notes.append(f"{float(params['mid_cut_s']):.0f} s bagian tengah dipotong")
    if params.get("false_ending"):
        y = false_ending(y, sr, rng)
        notes.append("ending palsu 0,6 s di 70%")
    if params.get("trim_start"):
        cut = int(float(params["trim_start"]) * sr)
        if y.shape[0] - cut > 5 * sr:
            y = y[cut:]
            notes.append(f"{float(params['trim_start']):.0f} s awal dibuang")
    if params.get("cents"):
        y = pitch(y, float(params["cents"]))
        notes.append(f"pitch {float(params['cents']):+.1f} sen (varispeed, "
                     f"durasi ikut ±0,5%)")
    if params.get("tilt_db"):
        y = tilt(y, sr, float(params["tilt_db"]))
        notes.append(f"high shelf +{float(params['tilt_db']):.1f} dB di atas 5 kHz")
    if params.get("macro_db"):
        y = macro(y, sr, float(params["macro_db"]))
        notes.append(f"gerak gain makro ±{float(params['macro_db']):.1f} dB / 14 s")
    if params.get("reverb_db"):
        y = reverb(y, sr, float(params["reverb_db"]))
        notes.append(f"plate reverb {float(params['reverb_db']):.0f} dB, ekor 0,7 s")
    if params.get("analogue"):
        y = analogue(y, sr)
        notes.append("saturasi harmonik genap 0,012, crosstalk -60 dB, "
                     "refleksi awal 14 ms -30 dB")
    if params.get("trim"):
        cut = int(float(params["trim"]) * sr)
        if y.shape[0] - cut > 5 * sr:
            y = y[:-cut]
            notes.append(f"{float(params['trim']):.0f} s ekor dipotong")
    if params.get("fade_in"):
        fi = int(float(params["fade_in"]) * sr)
        y[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 2
        notes.append(f"fade-in musik {float(params['fade_in']):.1f} s setelah room")
    if params.get("room"):
        y = room(y, rng, lead_s=float(params.get("lead", 0.9)),
                 tail_s=float(params.get("tail", 1.9)),
                 level_dbfs=float(params.get("room_level", -50.0)),
                 body_fade_s=float(params.get("end_fade", 0.9)))
        y = y * loudness.gain_to_true_peak(y, sr, float(params.get("peak", -1.0)))
        notes.append(f"room tone pink {float(params.get('room_level', -50.0)):.0f} "
                     f"dBFS di seluruh lagu, lead "
                     f"{float(params.get('lead', 0.9)):.1f} s + ekor fade "
                     f"{float(params.get('end_fade', 0.9)):.1f} s")
    if params.get("aac"):
        y = aac_hop(y, sr)
        notes.append("satu generasi AAC 256 kb/s sebelum MP3 320")
    if params.get("target_lufs"):
        y = match_lufs(y, sr, float(params["target_lufs"]),
                       float(params.get("tp_ceiling", -0.3)))
        notes.append(f"loudness diset ke {float(params['target_lufs']):.1f} LUFS "
                     f"dengan limiter+clip {float(params.get('tp_ceiling', -0.3)):+.1f} dBTP")
    return y, notes


def _syncsafe(n: int) -> bytes:
    return bytes(((n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F))


def drop_id3_frame(path: str | Path, frame_id: bytes = b"TSSE") -> None:
    """Remove one ID3v2.3 frame (the encoder string ffmpeg always writes)."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 10 or data[:3] != b"ID3" or data[3] != 3:
        return
    size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) \
        | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
    end = min(len(data), 10 + size)
    header = bytearray(data[:10])
    body = bytearray()
    i = 10
    while i + 10 <= end:
        fid = data[i:i + 4]
        if not fid.strip(b"\x00") or not fid.isalnum():
            break
        fsz = int.from_bytes(data[i + 4:i + 8], "big")
        total = 10 + fsz
        if total <= 0 or i + total > end:
            break
        if fid != frame_id:
            body += data[i:i + total]
        i += total
    header[6:10] = _syncsafe(len(body))
    p.write_bytes(bytes(header) + bytes(body) + data[end:])


def write_tags(path: str | Path, title: str, artist: str = "",
               year: str = "2026") -> None:
    """Attach plausible ID3v2.3 tags only (no encoder, no C2PA)."""
    p = Path(path)
    tmp = p.with_suffix(".tag" + p.suffix)
    args = [audio.ffmpeg_bin(), "-y", "-v", "error", "-i", str(p),
            "-c", "copy", "-map_metadata", "-1", "-id3v2_version", "3",
            "-write_xing", "0", "-write_id3v1", "0",
            "-metadata", f"title={title}"]
    if artist:
        args += ["-metadata", f"artist={artist}"]
    args += ["-metadata", f"date={year}", "-fflags", "+bitexact", str(tmp)]
    subprocess.run(args, check=True)
    drop_id3_frame(tmp)
    tmp.replace(p)


def _build_one(job: tuple) -> dict:
    """Build and measure one variant (top-level so processes can pickle it)."""
    # local imports: repair imports this module for the preset hook
    from .analyze import analyze, analyze_file
    from .repair import repair

    from . import quality

    src, outdir, profile, index, seed = job
    params = take(profile, index)
    s = seed + index * 17
    out = Path(outdir)
    x, sr, info = audio.load(src)
    before = analyze(x, sr, info)
    stem = Path(src).stem
    title = info.tags.get("title") or stem
    artist = info.tags.get("artist") or ""
    y, actions = repair(x, sr, before, seed=s,
                        warp_speed_min_pct=params["warp"][0],
                        warp_speed_max_pct=params["warp"][1])
    y, notes = postprocess(y, sr, np.random.default_rng(s), params)
    tp = loudness.true_peak_db(y, sr)
    if tp is not None and tp > -0.95:
        y = y * 10.0 ** ((-1.0 - tp) / 20.0)
    dst = out / f"{stem}.v{index + 1}.mp3"
    audio.save(dst, y, sr, bitrate="320k")
    write_tags(dst, title, artist)
    shipped, ssr, _ = audio.load(dst)
    q = quality.compare(x, shipped, ssr)
    after = analyze_file(str(dst))
    return {
        "variant": index + 1,
        "label": params.get("label", ""),
        "file": str(dst),
        "duration_s": round(shipped.shape[0] / ssr, 3),
        "bandwidth_hz": q["bandwidth_output_hz"],
        "band_deviation_weighted_db": q["band_deviation_weighted_db"],
        "lufs_delta": q["lufs_delta"],
        "stereo_corr": round(quality.measure(shipped, ssr)["corr"] or 0.0, 3),
        "score": after["score"],
        "generator_score": after["generator_score"],
        "steps": [a["step"] for a in actions],
        "realism": notes,
    }


def build_variants(src: str, outdir: str, count: int = 3,
                   profile: str = "undetected", seed: int = 7,
                   jobs: int = 1, on_start=None, on_done=None) -> dict:
    """Repair one source into a batch of detector-test variants.

    Every take runs the same engine chain with a different seed and realism
    take. Each shipped file is measured against the source and the whole batch
    is summarised as JSON. Takes are independent, so ``jobs`` > 1 runs them in
    separate processes; wall clock then follows one take instead of the count.

    ``on_start(before)`` fires with the source analysis, ``on_done(row)`` fires
    as each variant finishes (completion order, not index order) so a caller can
    stream results instead of waiting for the whole batch.
    """
    from .analyze import analyze

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    count = max(1, int(count))
    x, sr, info = audio.load(src)
    before = analyze(x, sr, info)
    del x
    if on_start is not None:
        on_start({"score": before["score"],
                  "generator_score": before["generator_score"],
                  "bandwidth_hz": before["metrics"]["effective_bandwidth_hz"]})

    todo = [(src, str(out), profile, i, seed) for i in range(count)]
    rows: list[dict] = []
    if jobs and jobs > 1 and count > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=min(int(jobs), count)) as pool:
            futures = [pool.submit(_build_one, job) for job in todo]
            for fut in as_completed(futures):
                row = fut.result()
                rows.append(row)
                if on_done is not None:
                    on_done(row)
    else:
        for job in todo:
            row = _build_one(job)
            rows.append(row)
            if on_done is not None:
                on_done(row)
    rows.sort(key=lambda r: r["variant"])
    return {"source": src, "preset": profile, "seed": seed,
            "before": {"score": before["score"],
                       "generator_score": before["generator_score"],
                       "bandwidth_hz": before["metrics"]["effective_bandwidth_hz"]},
            "variants": rows}
