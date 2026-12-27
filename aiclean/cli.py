"""Command line entry points.

    python -m aiclean analyze  <file> [--json out.json]
    python -m aiclean repair   <file> [-o out.wav] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyze import analyze_file
from .audio import DEFAULT_FORMAT, FORMATS, output_path
from .report import analysis_report, comparison_report
from .repair import repair_file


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
    r.add_argument(
        "--format", choices=list(FORMATS), default=DEFAULT_FORMAT, metavar="PROFIL",
        help="format keluaran: mp3 (default; CBR 320 kb/s, 44,1 kHz, stereo), "
             "wav24 atau wav16 (master lossless 44,1 kHz)",
    )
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
                      "quality_guard": not args.no_guard}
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

    return 1
