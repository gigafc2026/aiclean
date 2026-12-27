"""Text rendering: one analysis, and a before/after comparison."""

from __future__ import annotations

from typing import Any

LABELS = {
    "effective_bandwidth_hz": "Bandwidth efektif",
    "codec_expected_bandwidth_hz": "Cutoff baseline codec",
    "cliff_db_per_khz": "Kemiringan cutoff",
    "hf_void_db": "Lubang HF",
    "hf_shelf_db": "Top end vs midband",
    "noise_floor_dbfs": "Noise floor (frame sepi)",
    "noise_flatness": "Flatness noise",
    "digital_silence_ratio": "Senyap digital",
    "silence_runs": "Blok senyap ≥50 ms",
    "stereo_correlation": "Korelasi L/R",
    "stereo_width_db": "Lebar stereo",
    "hf_dynamics_db": "Dinamika 12-16 kHz",
    "hf_tracking_db": "Tracking HF-mid",
    "onset_rate_per_min": "Onset per menit",
    "onset_cv": "CV jarak onset",
    "grid_lock": "Kunci grid",
    "peak_dbfs": "Peak (per-sample)",
    "true_peak_dbtp": "True peak",
    "lufs_i": "Loudness integrated",
    "rms_dbfs": "RMS",
    "crest_db": "Crest factor",
    "clip_ratio": "Sample clipping",
    "dc_offset": "DC offset",
    "watermark_tones": "Nada watermark",
}

ORDER = [
    "effective_bandwidth_hz", "codec_expected_bandwidth_hz", "cliff_db_per_khz",
    "hf_void_db", "hf_shelf_db",
    "noise_floor_dbfs", "noise_flatness", "digital_silence_ratio", "silence_runs",
    "stereo_correlation", "stereo_width_db", "hf_dynamics_db", "hf_tracking_db",
    "onset_rate_per_min", "onset_cv", "grid_lock", "peak_dbfs",
    "true_peak_dbtp", "lufs_i", "rms_dbfs",
    "crest_db", "clip_ratio", "dc_offset", "watermark_tones",
]

UNITS = {
    "effective_bandwidth_hz": "Hz",
    "codec_expected_bandwidth_hz": "Hz",
    "cliff_db_per_khz": "dB/kHz",
    "hf_void_db": "dB",
    "hf_shelf_db": "dB",
    "noise_floor_dbfs": "dBFS",
    "stereo_width_db": "dB",
    "hf_dynamics_db": "dB",
    "hf_tracking_db": "dB",
    "peak_dbfs": "dBFS",
    "true_peak_dbtp": "dBTP",
    "lufs_i": "LUFS",
    "rms_dbfs": "dBFS",
    "crest_db": "dB",
}


def _fmt(key: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, list):
        if not value:
            return "tidak ada"
        return ", ".join(f"{t['freq_hz']:.0f}" for t in value) + " Hz"
    if key in {"digital_silence_ratio", "clip_ratio"}:
        return f"{value * 100:.3f} %"
    if isinstance(value, float):
        unit = UNITS.get(key, "")
        return f"{value:,.2f} {unit}".strip()
    return f"{value} {UNITS.get(key, '')}".strip()


def bar(score: float, width: int = 24) -> str:
    filled = int(round(score / 100.0 * width))
    return "█" * filled + "·" * (width - filled)


def analysis_report(a: dict[str, Any]) -> str:
    media = a.get("media") or {}
    m = a["metrics"]
    out: list[str] = []
    out.append("=" * 74)
    out.append("ANALISIS ARTEFAK")
    out.append("=" * 74)
    out.append(f"  Berkas      : {a.get('file') or '?'}")
    if media:
        br = media.get("bitrate_kbps")
        out.append(
            f"  Format      : {media.get('codec', '?')}"
            + (f" {br:.0f} kb/s" if br else "")
            + f", {m['sample_rate']} Hz, {m['channels']} kanal, {m['duration_s']:.1f} s"
        )
        tags = media.get("tags") or {}
        if tags:
            shown = ", ".join(f"{k}={v}" for k, v in list(tags.items())[:4])
            out.append(f"  Tag         : {shown}")
    out.append("")
    out.append("  METRIK SINYAL")
    for key in ORDER:
        if key not in m:
            continue
        out.append(f"    {LABELS.get(key, key):<26}: {_fmt(key, m[key])}")
    out.append("")
    out.append("  SKOR")
    out.append(f"    {'Artefak total':<23}: {a['score']:5.1f}/100  {bar(a['score'])}  {a['verdict']}")
    out.append(f"    {'Artefak pola generatif':<23}: {a['generator_score']:5.1f}/100  {bar(a['generator_score'])}  {a['generator_verdict']}")
    out.append("    Catatan: artefak pola generatif = subset artefak permukaan (indikatif),")
    out.append("    bukan penilaian asal-usul atau bukti audio buatan AI.")
    out.append("")
    if a["findings"]:
        out.append("  TEMUAN")
        for f in a["findings"]:
            origin = {
                "generator": "pola generatif",
                "codec": "codec/encoding",
                "mastering": "mastering",
            }.get(f["origin"], f["origin"])
            out.append(
                f"    [{origin:<14}] {f['label']}  "
                f"(bobot {f['severity']*f['weight']:.2f})"
            )
            for line in _wrap(f["detail"], 62):
                out.append(f"        {line}")
    else:
        out.append("  TEMUAN: tidak ada artefak di atas ambang.")
    out.append("=" * 74)
    return "\n".join(out)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def comparison_report(r: dict[str, Any]) -> str:
    b, a = r["before"], r["after"]
    bm, am = b["metrics"], a["metrics"]
    out = ["", "PERBANDINGAN SEBELUM / SESUDAH", "-" * 74,
           f"  {'METRIK':<26} {'SEBELUM':>13} {'SESUDAH':>13}   {'Δ':>10}"]
    delta_keys = [
        "effective_bandwidth_hz", "cliff_db_per_khz", "hf_void_db", "hf_shelf_db",
        "noise_floor_dbfs", "digital_silence_ratio", "stereo_correlation",
        "hf_dynamics_db", "hf_tracking_db", "peak_dbfs", "true_peak_dbtp",
        "lufs_i", "rms_dbfs", "crest_db",
    ]
    for key in delta_keys:
        if key not in bm or key not in am:
            continue
        bv, av = bm.get(key), am.get(key)
        if bv is None or av is None:
            continue
        d = av - bv
        if key in {"digital_silence_ratio"}:
            bstr, astr, dstr = f"{bv*100:.3f} %", f"{av*100:.3f} %", f"{d*100:+.3f} %"
        else:
            bstr, astr, dstr = f"{bv:,.2f}", f"{av:,.2f}", f"{d:+,.2f}"
        out.append(f"  {LABELS.get(key, key):<26} {bstr:>13} {astr:>13}   {dstr:>10}")
    out.append("")
    out.append(f"  {'Skor artefak total':<23}: {b['score']:.1f}  ->  {a['score']:.1f}"
               f"   ({a['score']-b['score']:+.1f})")
    out.append(f"  {'Artefak pola generatif':<23}: {b['generator_score']:.1f}  ->  {a['generator_score']:.1f}"
               f"   ({a['generator_score']-b['generator_score']:+.1f})")
    out.append("  (indikatif; kedua skor = artefak permukaan, bukan penilaian asal-usul)")
    out.append("")
    q = r.get("quality")
    if q:
        def _q(key: str, unit: str = "") -> str:
            v = q.get(key)
            return "n/a" if v is None else f"{v:+.2f} {unit}".strip()

        out.append("  KUALITAS TERHADAP SUMBER (keluaran terkirim)")
        out.append(f"    {'Deviasi band maks':<26}: {q['band_deviation_max_db']:.2f} dB "
                   f"(anggaran {q['tonal_budget_db']:.1f} dB)")
        out.append(f"    {'Deviasi band berbobot':<26}: {q['band_deviation_weighted_db']:.2f} dB")
        out.append(f"    {'Delta RMS':<26}: {_q('rms_delta_db', 'dB')}")
        out.append(f"    {'Delta loudness':<26}: {_q('lufs_delta', 'LU')}")
        out.append(f"    {'Delta korelasi stereo':<26}: {_q('stereo_corr_delta')}")
        out.append(f"    {'Bandwidth sumber → hasil':<26}: "
                   f"{q['bandwidth_source_hz']:.0f} → {q['bandwidth_output_hz']:.0f} Hz")
        out.append(f"    {'Korelasi envelope 7-16 kHz':<26}: "
                   f"{_q('hf_envelope_correlation')}")
        if q["band_deviation_max_db"] <= q["tonal_budget_db"] + 0.25:
            out.append("    Keseimbangan tonal di dalam anggaran (toleransi 0,25 dB); "
                       "tidak ada pita yang ditinggalkan.")
        else:
            out.append("    Di luar anggaran tonal: band di atas bergeser. Periksa "
                       "langkah yang bertanda quality_guard.")
    out.append("")
    if r["actions"]:
        out.append("  LANGKAH PERBAIKAN")
        for i, act in enumerate(r["actions"], 1):
            out.append(f"    {i}. {act['step']}")
            for line in _wrap(act["detail"], 64):
                out.append(f"       {line}")
    else:
        out.append("  LANGKAH PERBAIKAN: tidak ada yang perlu diperbaiki.")
    out.append("-" * 74)
    return "\n".join(out)
