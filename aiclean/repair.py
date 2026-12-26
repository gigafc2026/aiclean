"""The repair chain: eight named processors.

The spectral, temporal, dynamic and stereo passes only act on a measured
finding. The phase, warp and resample stages run whenever they are enabled:
AIClean does not measure phase regularity, watermark frame sync or tokenizer
quantisation traces, so there is no finding to gate them on.

1. ``spectral``  - buang tanda tangan frekuensi: nada narrow/watermark,
                   dinding lowpass sumber yang berat (harmonik sintetis), dan
                   HF yang terlalu halus. HF diisi dengan harmonik hasil
                   waveshaping non-linear asimetris atas band 3-7 kHz, bukan
                   bed noise.
2. ``temporal``  - pecah grid waktu yang terlalu presisi dengan micro-warp.
3. ``dynamic``   - ekspansi mikro-dinamis supaya envelope tidak "rata mesin".
4. ``stereo``    - koreksi polaritas, balance, mono-kan LF, dan lebar stereo.
5. ``phase``     - rantai all-pass bertingkat dengan LFO sangat lambat: acak
                   hubungan fase antar-frekuensi tanpa mengubah magnitudo.
6. ``warp``      - resampling halus dengan kurva sinus lambat: kecepatan putar
                   bergeser ±0,15-0,3% supaya blok watermark kehilangan sync.
7. ``resample``  - siklus sample rate non-kelipatan (44,1→48→40→44,1 kHz;
                   tahap antara yang memotong pita sumber dilewati) dengan dither
                   TPDF di tiap tahap antara untuk menghapus sisa kuantisasi
                   internal tokenizer/neural codec.
8. ``metadata``  - hapus seluruh tag kontainer (ID3/Xing/encoder/model hash).

Setiap langkah mencatat angka sebelum/sesudah yang benar-benar diukur.
Pengisian HF di spectral hanya berjalan untuk temuan lowpass sumber yang berat
(di atas toleransi 3 kHz), bukan untuk menutup cutoff buatan siklus sample-rate
sendiri; aksinya ditandai sintetis. Siklus sample-rate memilih laju antara yang
aman terhadap pita efektif sumber, sehingga tidak memotong isi yang sudah ada.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from . import audio, dsp, loudness
from .analyze import (
    LOWPASS_FREE_HZ, LOSSLESS_REFERENCE_HZ, analyze, lowpass_reference_hz, onset_times,
)

DEFAULTS = {
    "spectral": True,
    "temporal": True,
    "dynamic": True,
    "stereo": True,
    "phase": True,
    "warp": True,
    "resample": True,
    "metadata": True,
    "extend": True,              # bagian dari spectral: isi HF untuk lowpass sumber berat
    "room_tone": True,           # bagian dari spectral: hilangkan senyap digital
    "target_peak_db": -1.0,
    "stereo_target_corr": 0.55,
    "timing_jitter_ms": 15.0,
    "phase_stages": 8,
    "phase_lfo_min_hz": 0.1,
    "phase_lfo_max_hz": 0.5,
    "phase_sweep_oct": 0.5,
    "warp_speed_min_pct": 0.15,
    "warp_speed_max_pct": 0.30,
    "warp_cycle_min_s": 8.0,
    "warp_cycle_max_s": 12.0,
    "resample_rates_hz": (48000, 40000, 44100),
    "resample_bits": 16,
    "seed": 7,
}

# How far below the 3-7 kHz source band the shaped 7-16 kHz harmonics sit.
HARMONIC_MIX_DB = -18.0
# Extra headroom above the lowpass free zone so the refilled band clears it.
LOWPASS_EXTEND_MARGIN_HZ = 250.0

FEATURE_LABELS = {
    "spectral": "Spectral Artifact Removal",
    "temporal": "Temporal Pattern Normalization",
    "dynamic": "Dynamic Range Processing",
    "stereo": "Stereo Field Correction",
    "phase": "Phase Decorrelation",
    "warp": "Micro Time Warp",
    "resample": "Sample-Rate Cycle",
    "metadata": "Metadata Sanitization",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _db(x: np.ndarray) -> float:
    v = float(np.max(np.abs(x))) if x.size else 0.0
    return 20.0 * np.log10(v) if v > 0 else -200.0


def _action(step: str, target: str, before, after, detail: str) -> dict:
    return {"step": step, "target": target, "before": before,
            "after": after, "detail": detail}


# --------------------------------------------------------------------------- #
# 1. spectral artifact removal
# --------------------------------------------------------------------------- #
def _notch_tones(x: np.ndarray, sr: int, tones: list[dict]) -> tuple[np.ndarray, list[str]]:
    applied = []
    for t in tones[:6]:
        f = float(t["freq_hz"])
        if f <= 30 or f >= sr * 0.47:
            continue
        bw = max(40.0, f * 0.004)
        x = dsp.notch(x, sr, f, bw)
        applied.append(f"{f:.0f} Hz (Q≈{f / bw:.0f})")
    return x, applied


def _extend_bandwidth(x: np.ndarray, sr: int, analysis: dict,
                      rng: np.random.Generator):
    """Refill a heavy brickwalled HF with synthetic harmonics, not noise.

    The 3-7 kHz band is waveshaped and band-passed to the missing range. The
    new HF is mixed at ``HARMONIC_MIX_DB`` below that source band, so its level
    follows the instrument or voice instead of a noise-floor anchor at the
    cutoff, and every partial is an integer multiple of the source.

    The target stops at the lowpass reference minus the free zone plus a small
    margin: enough to clear the finding, not the top of the usable band. The
    result is synthetic content, so the action is marked accordingly. A cutoff
    created by our own sample-rate cycle is never refilled here.
    """
    m = analysis["metrics"]
    nyq = sr / 2.0
    fc = float(m["effective_bandwidth_hz"])
    if fc <= 0 or fc >= nyq * 0.90:
        return x, None
    reference = lowpass_reference_hz(sr, analysis.get("codec_baseline"))
    target = reference - LOWPASS_FREE_HZ + LOWPASS_EXTEND_MARGIN_HZ
    out_lo = max(fc, 7000.0)
    out_hi = min(target, sr * 0.45, LOSSLESS_REFERENCE_HZ)
    if out_hi <= out_lo * 1.02:
        return x, None

    hf, info = dsp.harmonic_hf(x, sr, rng, 3000.0, 7000.0, out_lo, out_hi)
    if not np.any(hf) or len(info["source_rms"]) != x.shape[1]:
        return x, None

    env = dsp.envelope(x, sr)
    env = uniform_filter1d(env, max(3, int(0.05 * sr)), mode="nearest")
    env = 0.25 + 0.75 * env
    env_rms = float(np.sqrt(np.mean(env ** 2))) or 1.0
    mix_gain = 10.0 ** (HARMONIC_MIX_DB / 20.0)

    y = x.copy()
    levels = []
    for ch in range(x.shape[1]):
        actual = float(np.sqrt(np.mean(hf[:, ch] ** 2)))
        src_rms = float(info["source_rms"][ch])
        if actual <= 1e-12 or src_rms <= 1e-12:
            continue
        add = hf[:, ch] * (src_rms * mix_gain / actual / env_rms) * env
        y[:, ch] += add
        levels.append(round(float(10 * np.log10(max(np.mean(add ** 2), 1e-20))), 1))
    if not levels:
        return x, None
    return y, {
        "from_hz": round(fc, 1),
        "to_hz": round(out_hi, 1),
        "reference_hz": round(reference, 1),
        "hf_level_dbfs": levels[0],
        "source_hz": info["source_hz"],
        "drive": info["drive"],
        "asymmetry": info["asymmetry"],
    }


def _restore_texture(x: np.ndarray, sr: int, analysis: dict,
                     rng: np.random.Generator, depth_db: float = -18.0):
    """Mix harmonically locked HF into 7-16 kHz where a vocoder flattened it."""
    m = analysis["metrics"]
    bw = float(m.get("effective_bandwidth_hz") or 0.0)
    lo = 7000.0
    hi = min(16000.0, (bw * 0.98) if bw else 16000.0)
    nyq = sr / 2.0
    if hi - lo < 2000.0 or hi / nyq >= 0.99:
        return x, None
    hf, info = dsp.harmonic_hf(x, sr, rng, 3000.0, 7000.0, lo, hi)
    if not np.any(hf):
        return x, None
    sos = signal.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    n = x.shape[0]

    # slow level movement so the new HF layer is not perfectly flat in time
    ctrl = max(16, int(n / (0.15 * sr)))
    tex = gaussian_filter1d(rng.standard_normal(ctrl), 1.0, mode="wrap")
    tex = 1.0 + 0.45 * np.tanh(2.0 * tex / (np.max(np.abs(tex)) + 1e-9))
    tex_t = np.interp(np.arange(n), np.linspace(0, n - 1, ctrl), tex)

    env = dsp.envelope(x, sr)
    env = uniform_filter1d(env, max(3, int(0.03 * sr)), mode="nearest")
    y = x.copy()
    levels = []
    for ch in range(x.shape[1]):
        cur = float(np.sqrt(np.mean(signal.sosfilt(sos, x[:, ch]) ** 2)))
        actual = float(np.sqrt(np.mean(hf[:, ch] ** 2)))
        if cur <= 1e-9 or actual <= 1e-12:
            continue
        mix = hf[:, ch] * (cur * 10.0 ** (depth_db / 20.0) / actual)
        y[:, ch] += mix * (0.3 + 0.7 * env) * tex_t
        levels.append(round(float(10 * np.log10(max(cur ** 2, 1e-20))), 1))
    if not levels:
        return x, None
    return y, {
        "band_hz": (lo, round(hi, 1)),
        "source_hz": info["source_hz"],
        "drive": info["drive"],
        "asymmetry": info["asymmetry"],
        "level_dbdepth": depth_db,
        "bed_level_dbfs": round(float(10 * np.log10(max(np.mean(
            (y - x) ** 2), 1e-20))), 1),
    }


def _room_tone(x: np.ndarray, rng: np.random.Generator,
               level_dbfs: float = -72.0) -> np.ndarray:
    amp = 10.0 ** (level_dbfs / 20.0)
    y = x.copy()
    for ch in range(x.shape[1]):
        y[:, ch] += rng.standard_normal(x.shape[0]) * amp
    return y


def _spectral(x: np.ndarray, sr: int, analysis: dict, rng: np.random.Generator,
              o: dict) -> tuple[np.ndarray, list[dict]]:
    m = analysis["metrics"]
    ids = {f["id"] for f in analysis["findings"]}
    actions: list[dict] = []
    y = x

    if "watermark" in ids and m.get("watermark_tones"):
        y, applied = _notch_tones(y, sr, m["watermark_tones"])
        if applied:
            actions.append(_action(
                "spectral_notch", "nada watermark", len(m["watermark_tones"]), len(applied),
                "Notch zero-phase pada " + ", ".join(applied)
                + ": puncak narrow yang tidak ikut turun saat musik berhenti."))

    # HF extension answers a measured source lowpass only. A cutoff created by
    # the sample-rate cycle is prevented by safe rate selection in that stage,
    # never patched by synthesising harmonics back on top of it.
    if o["extend"] and "lowpass" in ids:
        y, ext = _extend_bandwidth(y, sr, analysis, rng)
        if ext:
            band_txt = f"{ext['from_hz']:.0f}-{ext['to_hz']:.0f} Hz"
            detail = (
                f"HF {band_txt}, level {ext['hf_level_dbfs']} dBFS: harmonik sintetis dari "
                f"waveshaping non-linear asimetris (even/odd {ext['asymmetry']:.2f}, "
                f"drive {ext['drive']:.2f}) atas band {ext['source_hz'][0]:.0f}-"
                f"{ext['source_hz'][1]:.0f} Hz, di-bandpass ke {band_txt} lalu dicampur "
                f"{abs(HARMONIC_MIX_DB):.0f} dB di bawah level band sumber. Target "
                f"berhenti secukupnya di {ext['to_hz']:.0f} Hz (acuan lowpass "
                f"{ext['reference_hz']:.0f} Hz). Harmonik terikat ke nada dasar, "
                f"bukan bed noise.")
            act = _action(
                "spectral_bandwidth", "bandwidth", m["effective_bandwidth_hz"], ext["to_hz"],
                detail)
            act["synthetic"] = True
            actions.append(act)

    if "hf_smooth" in ids:
        y, tex = _restore_texture(y, sr, analysis, rng)
        if tex:
            actions.append(_action(
                "spectral_texture", "dinamika HF", m.get("hf_dynamics_db"), None,
                f"Harmonik {tex['band_hz'][0]:.0f}-{tex['band_hz'][1]:.0f} Hz dari waveshaping "
                f"non-linear asimetris (even/odd {tex['asymmetry']:.2f}, drive "
                f"{tex['drive']:.2f}) atas band {tex['source_hz'][0]:.0f}-"
                f"{tex['source_hz'][1]:.0f} Hz, dicampur pada {tex['level_dbdepth']} dB "
                f"di bawah isi band dengan gerak level acak dan envelope sinyal: "
                f"tekstur HF yang diratakan vocoder kembali terikat ke nada dasar."))

    if o["room_tone"] and m["digital_silence_ratio"] > 0.005:
        y = _room_tone(y, rng)
        actions.append(_action(
            "spectral_room_tone", "senyap digital", m["digital_silence_ratio"], 0.0,
            "Noise -72 dBFS ditambahkan: tidak ada lagi blok yang benar-benar nol."))

    return y, actions


# --------------------------------------------------------------------------- #
# 2. temporal pattern normalization
# --------------------------------------------------------------------------- #
def _temporal(x: np.ndarray, sr: int, analysis: dict, rng: np.random.Generator,
              jitter_ms: float) -> tuple[np.ndarray, dict | None]:
    m = analysis["metrics"]
    lock = float(m.get("grid_lock") or 0.0)
    cv = float(m.get("onset_cv") or 0.0)
    n = x.shape[0]
    dur = n / sr
    # only nudge files whose hit spacing is machine-regular; a played
    # performance is already irregular and must be left alone
    if n < 2 * sr or (cv > 0.012 and lock < 0.35):
        return x, None

    onsets = onset_times(x.mean(axis=1), sr)
    onsets = onsets[(onsets > 0.05) & (onsets < dur - 0.05)]
    if onsets.size < 4:
        return x, None

    # a jointed time map: each transient gets its own small offset, the
    # timeline between them just follows. Stretching the whole file instead
    # would wobble pitch on sustained material.
    # independent per hit: a smoothed walk moves neighbours together and leaves
    # the intervals (the thing being detected) untouched
    off = rng.standard_normal(onsets.size)
    off -= off.mean()
    peak = float(np.max(np.abs(off)))
    if peak <= 1e-9:
        return x, None
    off *= (jitter_ms / 1000.0) / peak

    knot_in = np.concatenate(([0.0], onsets, [dur]))
    gaps = np.diff(knot_in)
    limit = 0.04 * gaps  # never bend one interval by more than 4%
    off_full = np.concatenate(([0.0], off, [0.0]))
    for i in range(1, off_full.size):
        delta = float(np.clip(off_full[i] - off_full[i - 1], -limit[i - 1], limit[i - 1]))
        off_full[i] = off_full[i - 1] + delta
    # a random walk would let the tail of the track drift away; bound the total
    drift = float(np.max(np.abs(off_full)))
    bound = (jitter_ms / 1000.0) * 1.5
    if drift > bound > 0:
        off_full *= bound / drift
    knot_out = np.maximum.accumulate(knot_in + off_full + 1e-9)

    t = np.arange(n, dtype=np.float64) / sr
    src = np.clip(np.interp(t, knot_out, knot_in) * sr, 0.0, n - 1.0)
    grid = np.arange(n, dtype=np.float64)
    y = np.empty_like(x)
    for ch in range(x.shape[1]):
        y[:, ch] = np.interp(src, grid, x[:, ch])

    applied = float(np.std(off_full[1:-1])) * 1000.0
    worst = float(np.max(np.abs(off_full))) * 1000.0
    return y, _action(
        "temporal_shift", "grid onset", round(lock, 3), None,
        f"{onsets.size} transien digeser acak (σ {applied:.2f} ms, maks {worst:.1f} ms): "
        f"grid {lock * 100:.0f}% dan CV {cv:.3f} tidak lagi jatuh di satu kisi. "
        f"Tempo per interval dibatasi 4% supaya tidak terdengar sebagai pitch.")


# --------------------------------------------------------------------------- #
# 3. dynamic range processing
# --------------------------------------------------------------------------- #

def _dynamic(x: np.ndarray, sr: int, analysis: dict) -> tuple[np.ndarray, dict | None]:
    m = analysis["metrics"]
    crest = float(m.get("crest_db") or 0.0)
    if crest <= 0:
        return x, None
    k = 0.22 if crest < 8.0 else 0.12
    env = dsp.envelope(x, sr)
    env = uniform_filter1d(env, max(3, int(0.05 * sr)), mode="nearest")
    ref = 0.35
    g = np.power(np.maximum(env, 1e-4) / ref, k)
    g = np.clip(g, 0.72, 1.38)
    g /= float(np.mean(g))
    if float(np.std(20 * np.log10(g))) < 0.2:
        return x, None
    y = x * g[:, None]
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    new_crest = 20 * np.log10(peak / max(rms, 1e-12))
    span = float(np.max(20 * np.log10(g)) - np.min(20 * np.log10(g)))
    return y, _action(
        "dynamic_range", "crest factor", round(crest, 2), round(float(new_crest), 2),
        f"Ekspansi mikro-dinamis (k={k}) dengan rentang gain {span:.1f} dB pada follower "
        f"50 ms: transien dan decay mengikuti envelope alami, bukan level rata.")


# --------------------------------------------------------------------------- #
# 4. stereo field correction
# --------------------------------------------------------------------------- #

def _stereo(x: np.ndarray, sr: int, analysis: dict,
            target_corr: float) -> tuple[np.ndarray, dict | None]:
    if x.shape[1] < 2:
        return x, None
    m = analysis["metrics"]
    corr0 = m.get("stereo_correlation")
    L, R = x[:, 0].copy(), x[:, 1].copy()
    notes: list[str] = []

    if corr0 is not None and corr0 < -0.3:
        R = -R
        notes.append("polaritas kanan dibalik (korelasi negatif)")

    pl, pr = float(np.mean(L ** 2)), float(np.mean(R ** 2))
    if pl > 1e-12 and pr > 1e-12:
        diff = 10 * np.log10(pl / pr)
        if abs(diff) > 1.5:
            g = 10 ** (-diff / 40.0)
            L *= g
            R /= g
            notes.append(f"balance {diff:+.1f} dB dikoreksi setengah")

    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    side_hp = dsp.highpass(side[:, None], sr, 120.0, 2)[:, 0]
    tot = float(np.mean(side ** 2))
    low = float(np.mean((side - side_hp) ** 2))
    if tot > 1e-12 and low / tot > 0.05:
        side = side_hp
        notes.append("side di bawah 120 Hz dijadikan mono")

    m_pow = float(np.mean(mid ** 2))
    s_pow = float(np.mean(side ** 2))
    # only touch width when the image is actually unnatural: a normal mix sits
    # anywhere in 0.3-0.9 and must be left alone
    width_needed = corr0 is None or corr0 > 0.90 or corr0 < 0.30
    if width_needed and m_pow > 1e-12:
        want = (1.0 - target_corr) / (1.0 + target_corr)  # S^2/M^2 untuk korelasi target
        if s_pow < 1e-9 * m_pow:
            d = max(1, int(0.012 * sr))
            side = np.zeros_like(mid)
            side[d:] = mid[:-d]
            s_pow = float(np.mean(side ** 2))
            notes.append("side channel dibangun ulang dari mid (kanal duplikat)")
        if s_pow > 0:
            k = float(np.clip(np.sqrt(want * m_pow / s_pow), 0.35, 8.0))
            if abs(k - 1.0) > 0.05:
                side = side * k
                notes.append(f"lebar stereo x{k:.2f} menuju korelasi {target_corr:.2f}")

    if not notes:
        return x, None
    y = np.stack([mid + side, mid - side], axis=1)
    return y, _action(
        "stereo_field", "korelasi L/R", corr0, None,
        "; ".join(notes) + ".")


# --------------------------------------------------------------------------- #
# 5. phase decorrelation
# --------------------------------------------------------------------------- #
def _band_deviation_db(before: np.ndarray, after: np.ndarray, sr: int) -> tuple[float, float]:
    """Largest 1/3-octave level change and RMS change, in dB.

    Bands more than 40 dB below the loudest band carry only noise-floor
    residue, where a phase change can move a handful of samples by a few dB
    without any audible or tonal effect; they are left out.
    """
    f, p0 = signal.welch(before.mean(axis=1), fs=sr, nperseg=8192)
    _, p1 = signal.welch(after.mean(axis=1), fs=sr, nperseg=8192)
    upper = min(16000.0, sr * 0.45)
    fc = 100.0
    levels: list[tuple[float, float]] = []
    while fc * 1.12 <= upper:
        sel = (f >= fc / 1.06) & (f < fc * 1.06)
        if sel.sum() >= 2:
            l0 = 10.0 * np.log10(max(float(np.mean(p0[sel])), 1e-30))
            l1 = 10.0 * np.log10(max(float(np.mean(p1[sel])), 1e-30))
            levels.append((l0, l1 - l0))
        fc *= 2.0 ** (1.0 / 3.0)
    worst = 0.0
    if levels:
        floor = max(l0 for l0, _ in levels) - 40.0
        worst = max((abs(d) for l0, d in levels if l0 >= floor), default=0.0)
    rms0 = float(np.sqrt(np.mean(before ** 2)))
    rms1 = float(np.sqrt(np.mean(after ** 2)))
    rms_delta = 20.0 * np.log10(max(rms1, 1e-30) / max(rms0, 1e-30))
    return float(worst), float(rms_delta)


def _phase(x: np.ndarray, sr: int, rng: np.random.Generator,
           o: dict) -> tuple[np.ndarray, dict | None]:
    if x.size == 0 or float(np.max(np.abs(x))) <= 1e-12:
        return x, None
    stages = int(o["phase_stages"])
    f_lo, f_hi = 150.0, min(12000.0, sr * 0.40)
    y = dsp.phase_decorrelate(
        x, sr, rng, stages=stages, f_lo=f_lo, f_hi=f_hi,
        lfo_min_hz=float(o["phase_lfo_min_hz"]),
        lfo_max_hz=float(o["phase_lfo_max_hz"]),
        sweep_oct=float(o["phase_sweep_oct"]),
    )
    worst, rms_delta = _band_deviation_db(x, y, sr)
    return y, _action(
        "phase_decorrelate", "korelasi fase antar-frekuensi", None, round(worst, 2),
        f"{stages} tahap all-pass orde-1 (corner {f_lo:.0f}-{f_hi:.0f} Hz), tiap corner "
        f"diayun LFO {o['phase_lfo_min_hz']:.1f}-{o['phase_lfo_max_hz']:.1f} Hz "
        f"±{o['phase_sweep_oct']:.1f} oktaf: hubungan fase antar-frekuensi bergeser "
        f"halus tanpa notch. Level band 1/3 oktaf berubah maks {worst:.2f} dB, "
        f"RMS {rms_delta:+.2f} dB.")


# --------------------------------------------------------------------------- #
# 6. micro time warp
# --------------------------------------------------------------------------- #
def _warp(x: np.ndarray, sr: int, rng: np.random.Generator,
          o: dict) -> tuple[np.ndarray, dict | None]:
    if x.size == 0 or float(np.max(np.abs(x))) <= 1e-12:
        return x, None
    y, info = dsp.micro_warp(
        x, sr, rng,
        speed_min_pct=float(o["warp_speed_min_pct"]),
        speed_max_pct=float(o["warp_speed_max_pct"]),
        cycle_min_s=float(o["warp_cycle_min_s"]),
        cycle_max_s=float(o["warp_cycle_max_s"]),
    )
    if info["speed_pct"] <= 0:
        return x, None
    rms0 = float(np.sqrt(np.mean(x ** 2)))
    rms1 = float(np.sqrt(np.mean(y ** 2)))
    rms_delta = 20.0 * np.log10(max(rms1, 1e-30) / max(rms0, 1e-30))
    cents = 1200.0 * np.log2(1.0 + info["speed_pct"] / 100.0)
    return y, _action(
        "micro_warp", "sinkronisasi waktu-frekuensi", None, info["speed_pct"],
        f"Resampling halus kurva sinus: kecepatan putar ±{info['speed_pct']:.2f}% "
        f"(±{cents:.1f} sen), siklus {info['cycle_s']:.1f} s, posisi baca bergeser "
        f"maks {info['max_shift_ms']:.1f} ms; durasi dan jumlah sampel tetap. "
        f"Pitch terlalu kecil untuk terdengar fals, tetapi blok frame decoder "
        f"watermark kehilangan sinkronisasi waktu-frekuensi. RMS {rms_delta:+.2f} dB.")


# --------------------------------------------------------------------------- #
# 7. sample-rate cycle with TPDF dither
# --------------------------------------------------------------------------- #
def _sample_rate_cycle(x: np.ndarray, sr: int, rng: np.random.Generator,
                       o: dict, content_bw_hz: float | None = None
                       ) -> tuple[np.ndarray, dict | None]:
    if x.size == 0 or float(np.max(np.abs(x))) <= 1e-12:
        return x, None
    bw = float(content_bw_hz) if content_bw_hz else None
    y, info = dsp.sample_rate_cycle(
        x, sr, rng,
        rates=tuple(int(r) for r in o["resample_rates_hz"]),
        bits=int(o["resample_bits"]),
        content_bw_hz=bw,
    )
    chain = info["chain_hz"]
    if len(chain) < 2 or y.shape != x.shape:
        return x, None
    dur = x.shape[0] / sr
    chain_txt = " → ".join(str(r) for r in chain)
    stops = chain[1:-1]
    stage_txt = ""
    if stops:
        lowest = min(stops)
        stage_txt = (f" Tahap antara terendah {lowest} Hz menjaga Nyquist ke "
                     f"{lowest / 2.0:.0f} Hz")
        if bw:
            stage_txt += f" (di atas pita efektif sumber {bw:.0f} Hz)"
        stage_txt += "."
    skipped = info.get("skipped_hz") or []
    skip_txt = ""
    if skipped:
        skip_txt = (" Tahap " + ", ".join(str(r) for r in skipped)
                    + " Hz dilewati otomatis agar tidak memotong pita efektif sumber.")
    return y, _action(
        "sample_rate_cycle", "sisa kuantisasi tokenizer", None, info["dither_bits"],
        f"Resampling {chain_txt} Hz (durasi tetap {dur:.2f} s) dengan dither TPDF + "
        f"kuantisasi {info['dither_bits']}-bit di tiap tahap antara "
        f"(rms dither {info['dither_rms_dbfs']:.1f} dBFS): sisa kuantisasi internal "
        f"tokenizer/neural codec diacak ulang di luar grid aslinya."
        + stage_txt + skip_txt)


# --------------------------------------------------------------------------- #
# 8. orchestration
# --------------------------------------------------------------------------- #
def repair(x: np.ndarray, sr: int, analysis: dict, **opts) -> tuple[np.ndarray, list[dict]]:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in opts.items() if v is not None})
    rng = np.random.default_rng(int(o["seed"]))
    m = analysis["metrics"]
    y = np.asarray(x, dtype=np.float64).copy()
    actions: list[dict] = []

    # pre-conditioning: DC / rumble (not one of the named processors, just hygiene)
    if m["dc_offset"] > 1e-3:
        y = y - y.mean(axis=0)
        y = dsp.highpass(y, sr, 22.0, order=2)
        actions.append(_action(
            "dc_remove", "DC offset", round(m["dc_offset"], 5),
            round(float(np.max(np.abs(y.mean(axis=0)))), 6),
            "DC dibuang + highpass 22 Hz untuk membuang rumble."))

    ceiling = min(float(o["target_peak_db"]), -1.0)
    tp = loudness.true_peak_db(y, sr)
    if tp is not None and tp > ceiling:
        g = loudness.gain_to_true_peak(y, sr, ceiling)
        y = y * g
        actions.append(_action(
            "headroom", "true peak", round(tp, 2), loudness.true_peak_db(y, sr),
            f"Attenuasi {20 * np.log10(g):+.2f} dB: peak per-sample {_db(y):+.2f} dBFS, "
            f"true peak di bawah {ceiling:+.1f} dBTP."))

    if o["stereo"]:
        y, note = _stereo(y, sr, analysis, float(o["stereo_target_corr"]))
        if note:
            actions.append(note)

    if o["temporal"]:
        y, note = _temporal(y, sr, analysis, rng, float(o["timing_jitter_ms"]))
        if note:
            actions.append(note)

    if o["dynamic"]:
        y, note = _dynamic(y, sr, analysis)
        if note:
            actions.append(note)

    if o["phase"]:
        y, note = _phase(y, sr, rng, o)
        if note:
            actions.append(note)

    if o["warp"]:
        y, note = _warp(y, sr, rng, o)
        if note:
            actions.append(note)

    if o["resample"]:
        y, note = _sample_rate_cycle(y, sr, rng, o, float(m["effective_bandwidth_hz"]))
        if note:
            actions.append(note)

    # spectral runs last so the resample cycle cannot move extended HF; its
    # HF refill answers only a heavy source lowpass, never a self-made cut.
    if o["spectral"]:
        y, notes = _spectral(y, sr, analysis, rng, o)
        actions.extend(notes)

    target = float(o["target_peak_db"])
    tp = loudness.true_peak_db(y, sr)
    g = loudness.gain_to_true_peak(y, sr, target)
    y = y * g
    actions.append(_action(
        "normalize", "true peak akhir", round(tp, 2) if tp is not None else None,
        loudness.true_peak_db(y, sr),
        f"True peak diset ke {target:+.1f} dBTP (peak per-sample sekarang "
        f"{_db(y):+.2f} dBFS) — per-sample ke -1 dBFS bisa melewati 0 dBTP di platform."))

    if np.count_nonzero(np.abs(y) >= 1.0):
        y = np.clip(y, -0.999, 0.999)
        actions.append(_action(
            "safety", "hard clip", ">0", "0",
            "Masih ada sample ≥ 1.0 setelah normalisasi; dibatasi ke 0.999."))
    return y, actions


def repair_file(src: str, dst: str | None = None, out_format: str = audio.DEFAULT_FORMAT,
                **opts) -> dict:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in opts.items() if v is not None})

    fmt = audio.FORMATS[out_format]
    dst = audio.output_path(src, dst, fmt["ext"])

    x, sr, info = audio.load(src)
    before = analyze(x, sr, info)
    y, actions = repair(x, sr, before, **o)

    # ship it in a distribution format; the peak is re-checked afterwards
    # because interpolation overshoots by a few hundredths of a dB
    notes = [fmt["label"]]
    if fmt["sample_rate"] != sr:
        y = dsp.resample(y, sr, fmt["sample_rate"])
        sr = fmt["sample_rate"]
        notes.append(f"resample ke {fmt['sample_rate']} Hz")
    target = float(o["target_peak_db"])
    g = loudness.gain_to_true_peak(y, sr, target)
    if g < 1.0:
        y = y * g
        notes.append(f"true peak diset ulang {target:+.1f} dBTP setelah resample")
    actions.append(_action(
        "export_format", "format keluaran", None, out_format,
        ", ".join(notes) + "; ID3/Xing/encoder dan tag kontainer dikosongkan."))

    audio.save(dst, y, sr, **fmt["save"])

    # a lossy encoder can lift intersample peaks after the gain was applied, so
    # check the file that will actually ship and correct it once
    shipped, shipped_sr, _ = audio.load(dst)
    tp_out = loudness.true_peak_db(shipped, shipped_sr)
    if tp_out is not None and tp_out > target + 0.1:
        y = y * 10.0 ** ((target - tp_out) / 20.0)
        audio.save(dst, y, sr, **fmt["save"])
        tp_out = loudness.true_peak_db(*audio.load(dst)[:2])
        actions.append(_action(
            "export_peak", "true peak keluaran", None, tp_out,
            f"Encode menaikkan true peak di atas {target:+.1f} dBTP; diberi koreksi "
            f"gain lalu disimpan ulang agar target tetap terpenuhi."))

    if o["metadata"]:
        leftovers = audio.strip_all_metadata(dst)
        src_tags = sorted(info.tags)
        out_tags = sorted(audio.probe(dst).tags)
        detail = (f"{len(src_tags)} tag sumber dibuang"
                  + (f" ({', '.join(src_tags)})" if src_tags else "")
                  + "; ID3v2/ID3v1/Xing/encoder dimatikan saat encode")
        if out_tags:
            detail += f"; sisa di keluaran: {', '.join(out_tags)}"
        else:
            detail += "; keluaran bersih tanpa tag"
        if leftovers:
            detail += f"; dibersihkan ulang: {', '.join(leftovers)}"
        actions.append(_action("metadata", "tag kontainer",
                               len(src_tags), len(out_tags), detail + "."))

    y2, sr2, info2 = audio.load(dst)
    after = analyze(y2, sr2, info2)
    return {"before": before, "after": after, "actions": actions,
            "source": src, "output": dst, "format": out_format,
            "features": {k: bool(o[k]) for k in FEATURE_LABELS}}
