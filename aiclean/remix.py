"""Stem remix: the DAW-equivalent of the offline chain.

Separated stems (vocals/drums/bass/other from demucs) are rebalanced, given a
light vocal reverb, optionally re-tuned, and optionally have a drum-breakdown
window, then re-mixed and sent through the measured ``undetected`` preset before
export. The whole point is to touch the *content* mix, which surface processing
cannot reach.

    python -m aiclean remix out/stems/htdemucs/<nama> -o out/remix.mp3 \
        --vocals +1.5 --bass +1.0 --vocal-reverb -22 --mute-drums 120:6
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import signal

from . import audio, dsp, loudness, variants

SR = 44100
STEM_KEYS = ("vocals", "drums", "bass", "other")


def load_stems(folder: str) -> dict[str, np.ndarray]:
    """Load stems under ``folder``: 4 stems (vocals/drums/bass/other) or 2 stems
    (vocals + no_vocals/music), whichever demucs produced."""
    root = Path(folder)
    stems: dict[str, np.ndarray] = {}
    files = list(root.rglob("*.wav")) if root.is_dir() else []

    def find(*names: str):
        for n in names:
            hit = next((f for f in files if f.stem.lower() == n.lower()), None)
            if hit:
                return hit
        return None

    v = find("vocals")
    if v is None:
        raise FileNotFoundError(f"stem 'vocals' tidak ditemukan di {folder}")
    stems["vocals"], _, _ = audio.load(v)
    four = [find("drums"), find("bass"), find("other")]
    if all(f is not None for f in four):
        for key, f in zip(("drums", "bass", "other"), four):
            stems[key], _, _ = audio.load(f)
    else:
        m = find("no_vocals", "music", "instrumental", "accompaniment")
        if m is None:
            raise FileNotFoundError(
                f"stem musik (no_vocals/drums/bass/other) tidak ditemukan di {folder}")
        stems["music"], _, _ = audio.load(m)
    n = min(s.shape[0] for s in stems.values())
    return {k: v[:n] for k, v in stems.items()}


def _time_fit(x: np.ndarray, length: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Phase-vocoder time-fit to ``length`` samples, pitch preserved."""
    if x.shape[0] == length:
        return x
    stretch = x.shape[0] / length
    out = np.empty((length, x.shape[1]))
    omega = 2.0 * np.pi * np.arange(n_fft // 2 + 1) * hop / n_fft
    mid = x.mean(axis=1)
    S_m, _ = dsp.stft(mid, SR, n_fft, hop)
    frames = S_m.shape[0]
    out_frames = max(2, int(round(frames / stretch)))
    out_frames = max(out_frames, int(np.ceil((length - n_fft) / hop)) + 1)
    acc = np.angle(S_m[0])
    phase_m = np.empty((out_frames, S_m.shape[1]), dtype=complex)
    phase_m[0] = np.exp(1j * acc)
    for i in range(1, out_frames):
        s = min(frames - 1, int(round(i * stretch)))
        d = np.angle(S_m[s]) - np.angle(S_m[max(0, s - 1)]) - omega
        d = (d + np.pi) % (2.0 * np.pi) - np.pi
        acc += omega + d
        phase_m[i] = np.exp(1j * acc)
    for ch in range(x.shape[1]):
        S, _ = dsp.stft(x[:, ch], SR, n_fft, hop)
        idx = [min(frames - 1, int(round(i * stretch))) for i in range(out_frames)]
        diff = np.angle(S[idx]) - np.angle(S_m[idx])
        T = np.abs(S[idx]) * phase_m * np.exp(1j * diff)
        out[:, ch] = dsp.istft(T, n_fft, hop, length)
    return out


def vocal_pitch(x: np.ndarray, cents: float) -> np.ndarray:
    """Time-preserving retune of a stem (phase vocoder around the mid)."""
    if not cents:
        return x
    factor = 2.0 ** (-cents / 1200.0)
    up, down = round(100000 * factor), 100000
    g = np.gcd(up, down)
    z = signal.resample_poly(x, up // g, down // g, axis=0,
                             window=("kaiser", 10.0), padtype="line")
    y = _time_fit(z, x.shape[0])
    r = float(np.sqrt(np.mean(x ** 2))) / max(1e-12, float(np.sqrt(np.mean(y ** 2))))
    return y * r


def remix_stems(stems: dict[str, np.ndarray], sr: int, rng: np.random.Generator,
                gains: dict[str, float], vocal_reverb_db: float = 0.0,
                vocal_cents: float = 0.0,
                mute_drums: list[tuple[float, float]] | None = None,
                mute_bass: bool = False, reverb_kind: str = "schroeder",
                reverb_lp: float = 2500.0) -> np.ndarray:
    """Rebalance, re-tune, add vocal space and optionally drum breakdowns."""
    n_ch = next(iter(stems.values())).shape[1]
    n = min(s.shape[0] for s in stems.values())
    mix = np.zeros((n, n_ch))
    for key, st in stems.items():
        s = st[:n].copy()
        if key == "vocals" and vocal_cents:
            s = vocal_pitch(s, vocal_cents)
        if key == "drums" and mute_drums:
            for start, dur in mute_drums:
                a = min(n, int(start * sr))
                b = min(n, a + int(dur * sr))
                if b <= a:
                    continue
                fo = int(0.05 * sr)
                ramp = np.linspace(0.0, 1.0, fo)
                s[a:a + fo] *= (1.0 - ramp)[:, None]
                s[b - fo:b] *= ramp[:, None]
                s[a + fo:b - fo] = 0.0
        if key == "bass" and mute_bass and mute_drums:
            for start, dur in mute_drums:
                a = min(n, int(start * sr))
                b = min(n, a + int(dur * sr))
                s[a:b] = 0.0
        mix += s * 10.0 ** (gains.get(key, 0.0) / 20.0)
    if vocal_reverb_db:
        wet = variants.reverb(stems["vocals"][:n], sr, mix_db=vocal_reverb_db,
                              kind=reverb_kind, wet_lp_hz=reverb_lp)
        mix += wet - stems["vocals"][:n] * 10.0 ** (vocal_reverb_db / 20.0)
    return mix


def run_remix(stem_dir: str, dst: str, *, gains: dict[str, float] | None = None,
              vocal_reverb_db: float = 0.0, vocal_cents: float = 0.0,
              mute_drums: list[tuple[float, float]] | None = None,
              mute_bass: bool = False, reverb_kind: str = "schroeder",
              reverb_lp: float = 2500.0, lufs: float = 0.0,
              lufs_mode: str = "limiter", room_level: float = -50.0,
              seed: int = 7) -> dict:
    """Remix stems and ship through the measured ``undetected`` preset."""
    from .repair import repair_file

    stems = load_stems(stem_dir)
    sr = SR
    mix = remix_stems(stems, sr, np.random.default_rng(seed),
                      gains or {}, vocal_reverb_db, vocal_cents,
                      mute_drums, mute_bass, reverb_kind, reverb_lp)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0:
        mix = mix * (0.891 / max(peak, 1e-9))
    peak_db = -1.0
    extra: dict = {}
    if lufs:
        mix = variants.match_lufs(mix, sr, float(lufs), -0.3, mode=lufs_mode)
        peak_db = -0.3
        if lufs_mode == "clip":
            # the mix is already mastered: let repair leave the clipped peaks alone
            extra["declip"] = False
            peak_db = 1.0
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "mix.wav"
        audio.save(wav, mix, sr, subtype="PCM_24")
        result = repair_file(str(wav), dst, out_format="mp3", preset="undetected",
                             target_peak_db=peak_db, room_level=room_level, **extra)
    result["remix"] = {
        "gains": gains or {},
        "vocal_reverb_db": vocal_reverb_db,
        "vocal_cents": vocal_cents,
        "mute_drums": [list(w) for w in mute_drums] if mute_drums else None,
        "mute_bass": mute_bass,
    }
    return result
