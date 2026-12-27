"""Command line entry points.

    python -m aiclean analyze  <file> [--json out.json]
    python -m aiclean repair   <file> [-o out.wav] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .analyze import analyze_file
from .audio import DEFAULT_FORMAT, FORMATS, output_path
from .report import analysis_report, comparison_report
from .repair import repair_file
from .variants import PRESETS as PRESET_NAMES
from .variants import build_variants


def _clean(payload):
    """Drop numpy arrays and private keys so the result is JSON-serialisable."""
    if isinstance(payload, dict):
        return {k: _clean(v) for k, v in payload.items() if not k.startswith("_")}
    if isinstance(payload, list):
        return [_clean(v) for v in payload]
    if isinstance(payload, float):
        return round(payload, 4)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aiclean",
        description="Ukur dan rapikan artefak permukaan audio; skor bukan penilaian "
                    "asal-usul atau bukti buatan AI.",
    )
    p.add_argument("--version", action="version", version=f"aiclean {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="ukur metrik dan hitung skor artefak")
    a.add_argument("file")
    a.add_argument("--json", metavar="PATH", help="tulis hasil lengkap sebagai JSON")
    a.add_argument("--max-seconds", type=float, default=240.0,
                   help="batas durasi yang dianalisis (default 240 s)")

    r = sub.add_parser("repair", help="jalankan rantai perbaikan lalu analisis ulang")
    r.add_argument("file")
    r.add_argument("-o", "--output", metavar="PATH",
                   help="file keluaran (default: <nama>.clean.<ext> sesuai format)")
    r.add_argument("--json", metavar="PATH", help="tulis hasil lengkap sebagai JSON")
    r.add_argument("--skip", action="append", default=[], metavar="FITUR",
                   choices=["spectral", "temporal", "dynamic", "stereo", "phase", "warp",
                            "resample", "metadata", "extend", "room-tone"],
                   help="matikan satu processor (boleh diulang): spectral, temporal, "
                        "dynamic, stereo, phase, warp, resample, metadata, extend, "
                        "room-tone")
    r.add_argument("--peak", type=float, default=-1.0, metavar="DBTP",
                   help="target true peak akhir, diukur 4x oversampling "
                        "(default -1.0)")
    r.add_argument("--hf-method", choices=["hybrid", "sbr", "waveshape"],
                   default="hybrid",
                   help="cara mengisi HF: hybrid (default; SBR fase-terkunci + "
                        "waveshaping), sbr, atau waveshape")
    r.add_argument("--no-guard", action="store_true",
                   help="matikan quality gate (tahap yang menurunkan kualitas "
                        "tidak lagi dibatalkan)")
    r.add_argument("--gate-seconds", type=float, default=30.0, metavar="N",
                   help="jendela ukur quality gate dalam detik; 0 = seluruh "
                        "berkas (default 30, mulai 10%% durasi)")
    r.add_argument("--preset", choices=list(PRESET_NAMES), default="quality",
                   help="quality (default; hanya rantai pembersih) atau "
                        "undetected (tambah pitch -6 sen, room intro/ekor, hop "
                        "AAC, tag minimal)")
    r.add_argument(
        "--format", choices=list(FORMATS), default=DEFAULT_FORMAT, metavar="PROFIL",
        help="format keluaran: mp3 (default; CBR 320 kb/s, 44,1 kHz, stereo), "
             "wav24 atau wav16 (master lossless 44,1 kHz)",
    )

    v = sub.add_parser("variants", help="buat beberapa varian uji detektor dari satu berkas")
    v.add_argument("file")
    v.add_argument("-o", "--outdir", metavar="DIR",
                   help="folder keluaran (default: out/<nama>)")
    v.add_argument("--count", type=int, default=3, metavar="N",
                   help="jumlah varian (default 3)")
    v.add_argument("--seed", type=int, default=7, metavar="N",
                   help="seed dasar; tiap varian memakai seed berbeda (default 7)")
    v.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                   metavar="N", help="varian paralel dalam proses terpisah "
                                     "(default: min(4, inti-1))")
    v.add_argument("--preset", choices=list(PRESET_NAMES), default="undetected",
                   help="undetected (default) atau ablation (satu komponen per "
                        "varian) untuk mencari arah")
    v.add_argument("--json", metavar="PATH", help="tulis ringkasan varian sebagai JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "analyze":
        if not Path(args.file).is_file():
            print(f"aiclean: file tidak ditemukan: {args.file}", file=sys.stderr)
            return 2
        result = analyze_file(args.file, cap_s=args.max_seconds)
        print(analysis_report(result))
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(
                json.dumps(_clean(result), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"  JSON: {args.json}")
        return 0

    if args.command == "repair":
        src = Path(args.file)
        if not src.is_file():
            print(f"aiclean: file tidak ditemukan: {src}", file=sys.stderr)
            return 2
        fmt = FORMATS[args.format]
        dst = output_path(src, args.output, fmt["ext"])
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        opts: dict = {"target_peak_db": args.peak, "hf_method": args.hf_method,
                      "quality_guard": not args.no_guard, "preset": args.preset,
                      "gate_seconds": args.gate_seconds}
        for name in args.skip:
            opts[{"room-tone": "room_tone"}.get(name, name)] = False
        result = repair_file(str(src), dst, out_format=args.format, **opts)
        print(analysis_report(result["before"]))
        print(comparison_report(result))
        print(f"  Keluaran: {result['output']}  [{fmt['label']}]")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(
                json.dumps(_clean(result), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"  JSON: {args.json}")
        return 0

    if args.command == "variants":
        src = Path(args.file)
        if not src.is_file():
            print(f"aiclean: file tidak ditemukan: {src}", file=sys.stderr)
            return 2
        outdir = args.outdir or str(Path("out") / src.stem)
        print(f"Varian : {args.count} × MP3 CBR 320, stereo, tag minimal · "
              f"{args.jobs} proses paralel", flush=True)
        state: dict = {}

        def on_start(b: dict) -> None:
            state["before"] = b
            print(f"SUMBER : {src} — skor {b['score']:.1f} / pola generatif "
                  f"{b['generator_score']:.1f}, bandwidth {b['bandwidth_hz']:.0f} Hz",
                  flush=True)

        def on_done(row: dict) -> None:
            label = f"[{row['label']}] " if row.get("label") else ""
            print(f"  v{row['variant']} SIAP {label}: {row['file']} · "
                  f"{row['duration_s']:.2f} s · bw {row['bandwidth_hz']:.0f} Hz · "
                  f"deviasi band {row['band_deviation_weighted_db']:.2f} dB · skor "
                  f"{row['score']:.1f} · " + ", ".join(row["realism"]), flush=True)

        result = build_variants(str(src), outdir, count=args.count, seed=args.seed,
                                jobs=args.jobs, profile=args.preset,
                                on_start=on_start, on_done=on_done)
        print("  Uji tiap varian ke detektor beberapa kali, pakai median.", flush=True)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(
                json.dumps(_clean(result), indent=2, ensure_ascii=False),
                encoding="utf-8")
            print(f"  JSON: {args.json}")
        return 0

    return 1
