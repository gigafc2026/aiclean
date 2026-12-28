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

Setiap langkah mencatat angka sebelum/sesudah yang benar-benar diukur, dan
setiap langkah dilewatkan lewat quality gate: kalau sebuah tahap menurunkan
bandwidth, menggeser keseimbangan tonal lebih dari 0,8 dB, atau menggeser
RMS/loudness/korelasi di luar anggaran, tahap itu dibatalkan dan dicatat sebagai
``quality_guard`` alih-alih dikirim. Berkas hasil juga diukur terhadap sumbernya
(band deviation, delta loudness/RMS, korelasi HF) dan angkanya ikut dilaporkan.

Pengisian HF di spectral berjalan untuk temuan lowpass sumber yang berat (di atas
toleransi 3 kHz), bukan untuk menutup cutoff buatan siklus sample-rate sendiri;
aksinya ditandai sintetis. Isinya bukan bed noise: harmonik fase-terkunci hasil
spectral band replication dicampur waveshaping non-linear asimetris, dan levelnya
mengikuti band 3-7 kHz per frame. Siklus sample-rate memilih laju antara yang
aman terhadap pita efektif sumber, sehingga tidak memotong isi yang sudah ada.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from . import audio, dsp, loudness, quality, variants
from .analyze import (
    LOWPASS_FREE_HZ, LOSSLESS_REFERENCE_HZ, analyze, lowpass_reference_hz, onset_times,
    _find_tones,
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
    "declip": True,              # bangun ulang puncak yang clip (hygiene)
    "quality_guard": True,       # batalkan tahap yang melewati anggaran kualitas
    "gate_seconds": 30.0,        # jendela ukur gate; 0 = seluruh berkas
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
    "hf_method": "hybrid",       # hybrid | sbr | waveshape
    "hf_mix_db": -14.0,
    "preset": "quality",         # quality | undetected
    "room_level": -50.0,         # bed pink preset undetected (dBFS)
    "seed": 7,
}

# How far below the 3-7 kHz source band the shaped 7-16 kHz harmonics sit.
HARMONIC_MIX_DB = -14.0
# Extra headroom above the lowpass free zone so the refilled band clears it.
LOWPASS_EXTEND_MARGIN_HZ = 250.0
# Share of the waveshaper layer in the hybrid HF fill; the rest is phase-locked SBR.
SHAPER_SHARE = 0.30
# Share of decorrelated noise in the hybrid layer, for the stochastic part of a
# real top end (cymbal wash, breath). Normalised against the tonal layer.
NOISE_SHARE = 0.40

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
def _notch_tones(x: np.ndarray, sr: int, tones: list[dict],
                 analysis: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Notch marker tones in two passes: the first one hides the next.

    Removing the loudest narrow peaks uncovers weaker ones that were below the
    detector's threshold before, so the spectrum is measured again after pass
    one and up to four new tones are notched. Frequencies already handled are
    skipped and the second pass is capped so a denser marker set cannot turn
    the notch into a comb. Everything below 500 Hz is left alone: a bass
    fundamental reads as a "steady tone" but a notch there is audible as thin
    bottom end.
    """
    applied: list[str] = []
    done: list[float] = []

    def apply_pass(sig: np.ndarray, candidates: list[dict], limit: int,
                   label: str) -> np.ndarray:
        took = 0
        for t in candidates:
            if took >= limit:
                break
            f = float(t["freq_hz"])
            if f <= 500 or f >= sr * 0.47 or any(abs(f - d) < 25.0 for d in done):
                continue
            bw = max(40.0, f * 0.004)
            sig = dsp.notch(sig, sr, f, bw)
            done.append(f)
            applied.append(f"{f:.0f} Hz (Q≈{f / bw:.0f}{label})")
            took += 1
        return sig

    y = apply_pass(x, tones, 8, "")
    if not applied or analysis is None:
        return y, applied

    # measure on at most the first minute: markers are global, and the second
    # pass only needs a spectrum, not the whole file in memory
    mono = y.mean(axis=1)[: sr * 60]
    S, freqs = dsp.stft(mono, sr)
    power = np.mean(np.abs(S) ** 2, axis=0)
    again = _find_tones(mono, sr, power, freqs,
                        float(analysis["metrics"]["effective_bandwidth_hz"]))
    y = apply_pass(y, again, 4, ", pass 2")
    return y, applied


def _source_env(x: np.ndarray, sr: int, lo: float = 3000.0,
                hi: float = 7000.0) -> np.ndarray:
    """Mean-normalised level of the source band: the HF layer follows the notes.

    Takes the band itself rather than the full-band envelope, so the added top
    end is not gated by bass drum energy. The follower is smoothed and clipped
    to 0.2-2.0 around its mean, so it modulates depth instead of switching.
    """
    nyq = sr / 2.0
    sos = signal.butter(4, [lo / nyq, min(hi, nyq * 0.95) / nyq],
                        btype="bandpass", output="sos")
    band = signal.sosfiltfilt(sos, x, axis=0)
    band = 0.5 * np.max(np.abs(band), axis=1) + 0.5 * np.mean(np.abs(band), axis=1)
    env = uniform_filter1d(band, max(3, int(0.04 * sr)), mode="nearest")
    env = env - float(np.min(env))
    env = env / (float(np.mean(env)) or 1.0)
    return np.clip(env, 0.2, 2.0)


def _hf_layer(x: np.ndarray, sr: int, rng: np.random.Generator, lo: float,
              hi: float, method: str) -> tuple[np.ndarray, dict] | None:
    """Build the HF layer: phase-locked SBR, a shaped share and a noise share."""
    hf = np.zeros_like(x)
    info: dict = {}
    if method == "waveshape":
        hf, info = dsp.harmonic_hf(x, sr, rng, 3000.0, 7000.0, lo, hi)
        return (hf, info) if np.any(hf) else None
    if method in {"hybrid", "sbr"}:
        sbr, info = dsp.band_sbr(x, sr, rng, (3000.0, 7000.0), (lo, hi),
                                 depth_db=0.0)
        if not np.any(sbr):
            return None
        hf += sbr
    share = SHAPER_SHARE if method == "hybrid" else 0.0
    if share > 0:
        shaped, sinfo = dsp.harmonic_hf(x, sr, rng, 3000.0, 7000.0, lo, hi)
        if np.any(shaped):
            for ch in range(x.shape[1]):
                a = float(np.sqrt(np.mean(shaped[:, ch] ** 2)))
                b = float(np.sqrt(np.mean(hf[:, ch] ** 2)))
                if a > 1e-12 and b > 1e-12:
                    hf[:, ch] += shaped[:, ch] * (share * b / a)
            info["drive"] = sinfo.get("drive")
            info["asymmetry"] = sinfo.get("asymmetry")
    if method == "hybrid" and NOISE_SHARE > 0:
        # a real top end is not only partials: add decorrelated noise, filtered
        # to the same band and scaled to the tonal layer, so the fill has air
        # between the harmonics instead of a comb
        sos = signal.butter(4, [lo / (sr / 2.0), min(hi, sr * 0.45) / (sr / 2.0)],
                            btype="bandpass", output="sos")
        for ch in range(x.shape[1]):
            noise = signal.sosfilt(sos, rng.standard_normal(x.shape[0]))
            a = float(np.sqrt(np.mean(noise ** 2)))
            b = float(np.sqrt(np.mean(hf[:, ch] ** 2)))
            if a > 1e-12 and b > 1e-12:
                hf[:, ch] += noise * (NOISE_SHARE * b / a)
    return (hf, info) if np.any(hf) else None


def _extend_bandwidth(x: np.ndarray, sr: int, analysis: dict,
                      rng: np.random.Generator, method: str = "hybrid",
                      mix_db: float = HARMONIC_MIX_DB):
    """Refill a heavy brickwalled HF with phase-locked harmonics, not noise.

    The 3-7 kHz band is transposed upward by whole harmonics (``dsp.band_sbr``)
    and, in the default hybrid mode, blended with the asymmetric waveshaper at
    ``SHAPER_SHARE`` and decorrelated noise at ``NOISE_SHARE``. SBR keeps every
    new partial phase-locked to its source and sets its level per frame, so the
    top follows attacks and decays instead of sitting on a flat shelf; the
    waveshaper adds the even/odd partials a real instrument produces, the noise
    share is the stochastic part of a real top end. The whole layer is mixed
    ``mix_db`` below the source band, measured per channel.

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
    # stop well before the top of the band, but never below the lossless rule:
    # a low-bitrate source has a low baseline, and the 320 kb/s export would
    # otherwise re-open the same finding against the higher export baseline
    target = max(reference, LOSSLESS_REFERENCE_HZ) - LOWPASS_FREE_HZ + LOWPASS_EXTEND_MARGIN_HZ
    out_lo = max(fc, 7000.0)
    out_hi = min(target, sr * 0.45, LOSSLESS_REFERENCE_HZ)
    if out_hi <= out_lo * 1.02:
        return x, None

    built = _hf_layer(x, sr, rng, out_lo, out_hi, method)
    if built is None:
        return x, None
    hf, info = built
    if len(info.get("source_rms", [None] * x.shape[1])) != x.shape[1] \
            and info.get("drive") is None:
        pass

    src_sos = signal.butter(4, [3000.0 / nyq, min(7000.0, nyq * 0.95) / nyq],
                            btype="bandpass", output="sos")
    env = _source_env(x, sr)
    mix_gain = 10.0 ** (float(mix_db) / 20.0)

    y = x.copy()
    levels = []
    source_rms = []
    for ch in range(x.shape[1]):
        actual = float(np.sqrt(np.mean(hf[:, ch] ** 2)))
        src_rms = float(np.sqrt(np.mean(signal.sosfiltfilt(src_sos, x[:, ch]) ** 2)))
        if actual <= 1e-12 or src_rms <= 1e-12:
            continue
        add = hf[:, ch] * (src_rms * mix_gain / actual) * env
        y[:, ch] += add
        levels.append(round(float(10 * np.log10(max(np.mean(add ** 2), 1e-20))), 1))
        source_rms.append(round(src_rms, 6))
    if not levels:
        return x, None
    info["source_rms"] = source_rms
    return y, {
        "from_hz": round(fc, 1),
        "to_hz": round(out_hi, 1),
        "reference_hz": round(reference, 1),
        "hf_level_dbfs": levels[0],
        "mix_db": float(mix_db),
        "method": method,
        "harmonics": info.get("harmonics"),
        "source_hz": info.get("source_hz", (3000.0, 7000.0)),
        "drive": info.get("drive"),
        "asymmetry": info.get("asymmetry"),
    }


def _restore_texture(x: np.ndarray, sr: int, analysis: dict,
                     rng: np.random.Generator, depth_db: float = -18.0,
                     method: str = "hybrid"):
    """Mix phase-locked HF into 7-16 kHz where a vocoder flattened it."""
    m = analysis["metrics"]
    bw = float(m.get("effective_bandwidth_hz") or 0.0)
    lo = 7000.0
    hi = min(16000.0, (bw * 0.98) if bw else 16000.0)
    nyq = sr / 2.0
    if hi - lo < 2000.0 or hi / nyq >= 0.99:
        return x, None
    built = _hf_layer(x, sr, rng, lo, hi, method)
    if built is None:
        return x, None
    hf, info = built
    sos = signal.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    n = x.shape[0]

    # slow level movement so the new HF layer is not perfectly flat in time
    ctrl = max(16, int(n / (0.15 * sr)))
    tex = gaussian_filter1d(rng.standard_normal(ctrl), 1.0, mode="wrap")
    tex = 1.0 + 0.45 * np.tanh(2.0 * tex / (np.max(np.abs(tex)) + 1e-9))
    tex_t = np.interp(np.arange(n), np.linspace(0, n - 1, ctrl), tex)
    env = uniform_filter1d(dsp.envelope(x, sr), max(3, int(0.03 * sr)), mode="nearest")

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
        "method": method,
        "harmonics": info.get("harmonics"),
        "source_hz": info.get("source_hz", (3000.0, 7000.0)),
        "drive": info.get("drive"),
        "asymmetry": info.get("asymmetry"),
        "level_dbdepth": depth_db,
        "bed_level_dbfs": round(float(10 * np.log10(max(np.mean(
            (y - x) ** 2), 1e-20))), 1),
    }


def _room_tone(x: np.ndarray, rng: np.random.Generator, analysis: dict,
               target_psd_dbfs: float = -87.0) -> tuple[np.ndarray, float]:
    """Pink room tone with a slow level drift, not flat white hiss.

    A dead floor is measured as a power density (-85 dBFS is the finding
    threshold), so the level is chosen to land just under that instead of at a
    fixed broadband number. A floor that is already alive gets the subtle
    -72 dBFS layer; a dead one gets what it takes, capped at -46 dBFS so a
    loud bed of hiss never appears. Real rooms are pink and never perfectly
    steady, so the layer is pink and its level drifts.
    """
    src_psd = float(analysis["metrics"].get("noise_floor_dbfs") or -200.0)
    if src_psd < -88.0:
        # pink noise measures about 33 dB under its broadband RMS in 400-8k
        level_dbfs = float(np.clip(target_psd_dbfs + 33.0, -72.0, -46.0))
    else:
        level_dbfs = -72.0
    n = x.shape[0]
    ctrl = max(8, n // 4410)
    drift = gaussian_filter1d(rng.standard_normal(ctrl), 1.5, mode="wrap")
    drift = 1.0 + 0.35 * np.tanh(drift / (np.max(np.abs(drift)) + 1e-9))
    drift_t = np.interp(np.arange(n), np.linspace(0, n - 1, ctrl), drift) \
        if ctrl > 1 else np.ones(n)
    y = x.copy()
    for ch in range(x.shape[1]):
        amp = 10.0 ** (level_dbfs / 20.0)
        y[:, ch] += dsp.pink_noise(n, rng) * amp * drift_t
    return y, level_dbfs


def _spectral(x: np.ndarray, sr: int, analysis: dict, rng: np.random.Generator,
              o: dict) -> tuple[np.ndarray, list[dict]]:
    m = analysis["metrics"]
    ids = {f["id"] for f in analysis["findings"]}
    actions: list[dict] = []
    y = x

    if "watermark" in ids and m.get("watermark_tones"):
        y, applied = _notch_tones(y, sr, m["watermark_tones"], analysis)
        if applied:
            actions.append(_action(
                "spectral_notch", "nada watermark", len(m["watermark_tones"]), len(applied),
                "Notch zero-phase pada " + ", ".join(applied)
                + ": puncak narrow yang tidak ikut turun saat musik berhenti."))

    # HF extension answers a measured source lowpass only. A cutoff created by
    # the sample-rate cycle is prevented by safe rate selection in that stage,
    # never patched by synthesising harmonics back on top of it.
    if o["extend"] and "lowpass" in ids:
        y, ext = _extend_bandwidth(y, sr, analysis, rng, str(o["hf_method"]),
                                   float(o["hf_mix_db"]))
        if ext:
            band_txt = f"{ext['from_hz']:.0f}-{ext['to_hz']:.0f} Hz"
            if ext["method"] == "sbr":
                how = ("harmonik fase-terkunci spectral band replication "
                       "(fase partial = k× fase sumber)")
            elif ext["method"] == "waveshape":
                how = ("waveshaping non-linear asimetris (even/odd "
                       f"{ext['asymmetry']:.2f}, drive {ext['drive']:.2f})")
            else:
                how = ("harmonik fase-terkunci spectral band replication yang "
                       "dicampur waveshaping non-linear asimetris (even/odd "
                       f"{ext['asymmetry']:.2f}, drive {ext['drive']:.2f}) "
                       f"{SHAPER_SHARE * 100:.0f}% dan noise terdekorrelasi "
                       f"{NOISE_SHARE * 100:.0f}%")
            detail = (
                f"HF {band_txt}, level {ext['hf_level_dbfs']} dBFS: pengisian HF sintetis "
                f"dengan {how} atas band "
                f"{ext['source_hz'][0]:.0f}-{ext['source_hz'][1]:.0f} Hz, di-bandpass "
                f"ke {band_txt} lalu dicampur {abs(ext['mix_db']):.0f} dB di bawah "
                f"level band sumber per frame, dengan envelope band 3-7 kHz. Target "
                f"berhenti secukupnya di {ext['to_hz']:.0f} Hz (acuan lowpass "
                f"{ext['reference_hz']:.0f} Hz). Partial terikat ke nada dasar, "
                f"noise ikut envelope band sumber — bukan bed noise lepas.")
            act = _action(
                "spectral_bandwidth", "bandwidth", m["effective_bandwidth_hz"], ext["to_hz"],
                detail)
            act["synthetic"] = True
            act["method"] = ext["method"]
            actions.append(act)

    if "hf_smooth" in ids:
        y, tex = _restore_texture(y, sr, analysis, rng, method=str(o["hf_method"]))
        if tex:
            actions.append(_action(
                "spectral_texture", "dinamika HF", m.get("hf_dynamics_db"), None,
                f"HF {tex['band_hz'][0]:.0f}-{tex['band_hz'][1]:.0f} Hz: harmonik "
                f"fase-terkunci (spectral band replication) + waveshaping non-linear "
                f"asimetris (even/odd {tex['asymmetry']:.2f}, drive {tex['drive']:.2f}) "
                f"atas band {tex['source_hz'][0]:.0f}-{tex['source_hz'][1]:.0f} Hz, "
                f"dicampur pada {tex['level_dbdepth']} dB di bawah isi band dengan "
                f"gerak level acak dan envelope sinyal: tekstur HF yang diratakan "
                f"vocoder kembali terikat ke nada dasar, bukan bed noise."))

    if o["room_tone"] and m["digital_silence_ratio"] > 0.005:
        y, level = _room_tone(y, rng, analysis)
        actions.append(_action(
            "spectral_room_tone", "senyap digital", m["digital_silence_ratio"], 0.0,
            f"Room tone pink {level:.0f} dBFS (PSD di bawah ambang -85 dBFS) "
            f"dengan drift level lambat: tidak ada lagi blok yang benar-benar nol."))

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
    y = dsp._lanczos_read(x, src)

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
    gate_s = float(o.get("gate_seconds") or 0.0)
    m = analysis["metrics"]
    y = np.asarray(x, dtype=np.float64).copy()
    actions: list[dict] = []

    # pre-conditioning: DC / rumble and clipped peaks (hygiene, no named processor)
    if m["dc_offset"] > 1e-3:
        y = y - y.mean(axis=0)
        y = dsp.highpass(y, sr, 22.0, order=2)
        actions.append(_action(
            "dc_remove", "DC offset", round(m["dc_offset"], 5),
            round(float(np.max(np.abs(y.mean(axis=0)))), 6),
            "DC dibuang + highpass 22 Hz untuk membuang rumble."))

    if o["declip"] and m["clip_ratio"] > 0.00005:
        rebuilt, runs = dsp.declip(y, sr)
        if runs:
            y = rebuilt
            actions.append(_action(
                "declip", "clipping", round(m["clip_ratio"], 6), None,
                f"{runs} puncak rata (flat-top) dibangun ulang dengan jembatan "
                f"Hermite dari nilai dan slope tetangga yang belum clip: puncak "
                f"bulat lagi, bukan persegi."))

    ceiling = float(o["target_peak_db"])
    tp = loudness.true_peak_db(y, sr)
    if tp is not None and tp > ceiling:
        g = loudness.gain_to_true_peak(y, sr, ceiling)
        y = y * g
        actions.append(_action(
            "headroom", "true peak", round(tp, 2), loudness.true_peak_db(y, sr),
            f"Attenuasi {20 * np.log10(g):+.2f} dB: peak per-sample {_db(y):+.2f} dBFS, "
            f"true peak di bawah {ceiling:+.1f} dBTP."))

    def stage(name: str, fn, *, allow_corr: bool = True,
              band_budget: float = quality.MAX_BAND_DB,
              weighted_budget: float = quality.MAX_WEIGHTED_BAND_DB) -> None:
        """Run one stage behind the quality gate and revert it when it costs."""
        nonlocal y
        before_m = quality.measure(y, sr, gate_s) if o["quality_guard"] else None
        out, note = fn(y)
        if not note:
            return
        if before_m is not None:
            after_m = quality.measure(out, sr, gate_s)
            reasons = quality.gate(before_m, after_m, allow_corr=allow_corr,
                                   band_budget=band_budget,
                                   weighted_budget=weighted_budget)
            if reasons:
                actions.append(_action(
                    "quality_guard", name, "diterapkan", "dibatalkan",
                    "Tahap dibatalkan karena melewati anggaran kualitas: "
                    + "; ".join(reasons) + ". Sampel tahap ini tidak dipakai."))
                return
        y = out
        actions.append(note)

    if o["stereo"]:
        stage("korelasi stereo", lambda v: _stereo(
            v, sr, analysis, float(o["stereo_target_corr"])), allow_corr=False)

    if o["temporal"]:
        stage("grid onset", lambda v: _temporal(
            v, sr, analysis, rng, float(o["timing_jitter_ms"])),
            band_budget=6.0, weighted_budget=0.6)

    if o["dynamic"]:
        stage("crest factor", lambda v: _dynamic(v, sr, analysis))

    if o["phase"]:
        stage("fase antar-frekuensi", lambda v: _phase(v, sr, rng, o),
              allow_corr=False)

    if o["warp"]:
        stage("sinkronisasi waktu-frekuensi", lambda v: _warp(v, sr, rng, o),
              allow_corr=False, band_budget=6.0, weighted_budget=0.6)

    if o["resample"]:
        stage("sisa kuantisasi tokenizer", lambda v: _sample_rate_cycle(
            v, sr, rng, o, float(m["effective_bandwidth_hz"])))

    # spectral runs last so the resample cycle cannot move extended HF; its
    # HF refill answers only a heavy source lowpass, never a self-made cut.
    if o["spectral"]:
        before_m = quality.measure(y, sr, gate_s) if o["quality_guard"] else None
        out, notes = _spectral(y, sr, analysis, rng, o)
        if notes:
            reasons = []
            if before_m is not None:
                # the refill is *supposed* to lift the bands above the old
                # cutoff, so only its bandwidth/RMS cost is gated
                reasons = quality.gate(before_m, quality.measure(out, sr, gate_s),
                                       check_bands=False)
            if reasons:
                actions.append(_action(
                    "quality_guard", "bandwidth / tekstur HF", "diterapkan", "dibatalkan",
                    "Tahap dibatalkan karena melewati anggaran kualitas: "
                    + "; ".join(reasons) + "."))
            else:
                y = out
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

    preset = str(o.get("preset") or "quality")
    take = variants.take(preset, 0) if preset in variants.PRESETS else None
    if take is not None and preset != "quality":
        # preset defaults only; explicit caller values still win
        for key, val in (("warp_speed_min_pct", take["warp"][0]),
                         ("warp_speed_max_pct", take["warp"][1])):
            if key not in opts or opts[key] is None:
                o[key] = val

    x, sr, info = audio.load(src)
    before = analyze(x, sr, info)
    y, actions = repair(x, sr, before, **o)

    if take is not None and preset != "quality":
        take["peak"] = float(o["target_peak_db"])
        take["room_level"] = float(o["room_level"])
        rng = np.random.default_rng(int(o["seed"]))
        y, post_notes = variants.postprocess(y, sr, rng, take)
        target = float(o["target_peak_db"])
        tp = loudness.true_peak_db(y, sr)
        if tp is not None and tp > target + 0.05:
            y = y * 10.0 ** ((target - tp) / 20.0)
            post_notes.append(f"true peak dikoreksi ke {target:+.1f} dBTP setelah "
                              f"tahap preset")
        actions.append(_action(
            "preset", "preset " + preset, None, preset,
            "; ".join(post_notes) + ". Profil ini mengejar kemiripan rekaman, "
            "bukan angka artefak."))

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
        if take is not None and preset != "quality":
            title = info.tags.get("title") or Path(src).stem
            artist = info.tags.get("artist") or ""
            variants.write_tags(dst, title, artist)
            detail += "; tag minimal ditulis ulang (title"
            detail += ", artist" if artist else ""
            detail += ", date) tanpa encoder"
        actions.append(_action("metadata", "tag kontainer",
                               len(src_tags), len(audio.probe(dst).tags), detail + "."))

    y2, sr2, info2 = audio.load(dst)
    after = analyze(y2, sr2, info2)
    # proof against the source, measured on the file that actually ships
    q = quality.compare(x, y2, sr2)
    return {"before": before, "after": after, "actions": actions,
            "quality": q,
            "source": src, "output": dst, "format": out_format,
            "features": {k: bool(o[k]) for k in FEATURE_LABELS}}
