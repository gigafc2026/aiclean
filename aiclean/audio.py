"""Decoding / encoding through ffmpeg, so any container ffmpeg knows about works.

ffmpeg is located from PATH or from the ``imageio-ffmpeg`` wheel, which ships a
static binary and needs no root install.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import dsp

_FFMPEG: str | None = None


def ffmpeg_bin() -> str:
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    found = shutil.which("ffmpeg")
    if found:
        _FFMPEG = found
        return found
    try:
        import imageio_ffmpeg

        _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        return _FFMPEG
    except Exception as exc:  # pragma: no cover - environment problem
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


def _run(args: list[str], stdin_bytes: bytes | None = None) -> tuple[int, bytes, str]:
    proc = subprocess.run(
        args,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", "replace")


# Distribution-shaped output profiles. A detector routinely reads the container
# before it reads the music: a 24-bit WAV rendered from an MP3 is not a file
# anyone actually ships, so offer the two formats a track is released in.
# ``save`` holds the keyword arguments for save() below.
FORMATS: dict[str, dict] = {
    "wav24": {"ext": ".wav", "label": "WAV 24-bit/44,1 kHz", "sample_rate": 44100,
              "save": {"subtype": "PCM_24"}},
    "wav16": {"ext": ".wav", "label": "WAV 16-bit/44,1 kHz", "sample_rate": 44100,
              "save": {"subtype": "PCM_16"}},
    "mp3": {"ext": ".mp3", "label": "MP3 CBR 320 kb/s / 44,1 kHz / stereo",
            "sample_rate": 44100, "save": {"bitrate": "320k"}},
}

# Default export profile: distribution MP3; wav24/wav16 stay available for lossless masters.
DEFAULT_FORMAT = "mp3"


def output_path(src: str | os.PathLike, dst: str | os.PathLike | None, ext: str) -> str:
    """Resolve the output path for a format, forcing the matching extension."""
    if dst is None:
        stem = Path(src).with_suffix("")
        return str(stem.parent / f"{stem.name}.clean{ext}")
    p = Path(dst)
    return str(p if p.suffix.lower() == ext else p.with_suffix(ext))


@dataclass
class MediaInfo:
    path: str
    container: str = ""
    codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    bitrate_kbps: float | None = None
    duration_s: float | None = None
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "container": self.container,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bitrate_kbps": self.bitrate_kbps,
            "duration_s": self.duration_s,
            "tags": self.tags,
        }


_TAG_RE = re.compile(r"^\s{2,}([A-Za-z0-9_\-]+)\s*:\s(.+)$")


def probe(path: str | os.PathLike) -> MediaInfo:
    """Read container/codec/stream details and container tags with ffmpeg -i."""
    code, _, err = _run([ffmpeg_bin(), "-hide_banner", "-i", str(path)])
    info = MediaInfo(path=str(path))
    in_meta = False
    for line in err.splitlines():
        s = line.strip()
        if s.startswith("Input #0"):
            m = re.search(r",\s*([^,]+?)\s+from", s)
            info.container = (m.group(1) if m else "").strip()
        if "Stream #" in s and "Audio:" in s:
            m = re.search(r"Audio:\s*([^,]+)", s)
            if m and not info.codec:
                info.codec = m.group(1).strip()
            m = re.search(r",\s*(\d+)\s*Hz", s)
            if m:
                info.sample_rate = int(m.group(1))
            if "mono" in s:
                info.channels = 1
            elif "stereo" in s:
                info.channels = 2
            else:
                m = re.search(r",\s*(\d+)\s*channels", s)
                if m:
                    info.channels = int(m.group(1))
            m = re.search(r",\s*(\d+)\s*kb/s", s)
            if m:
                info.bitrate_kbps = float(m.group(1))
        m = re.match(r"^\s*Duration:\s*(\d+):(\d+):(\d+\.?\d*)", line)
        if m:
            h, mi, se = int(m.group(1)), int(m.group(2)), float(m.group(3))
            info.duration_s = round(h * 3600 + mi * 60 + se, 3)
        # ffmpeg prints container tags *before* the Stream line, so this block
        # must not wait for info.codec. Tags are indented by four spaces and
        # follow a "Metadata:" header; anything less indented ends the block.
        if s.startswith("Metadata:"):
            in_meta = True
            continue
        if in_meta:
            if not line.startswith("    "):
                in_meta = False
            else:
                m = _TAG_RE.match(line)
                if m:
                    key, val = m.group(1).strip(), m.group(2).strip()
                    if key.lower() not in {"major_brand", "minor_version",
                                           "compatible_brands", "vendor_id",
                                           "handler_name"}:
                        info.tags.setdefault(key, val)
                continue
    return info


def load(path: str | os.PathLike) -> tuple[np.ndarray, int, MediaInfo]:
    """Decode any ffmpeg-readable file to float64 PCM, shape (samples, channels)."""
    info = probe(path)
    sr = info.sample_rate or 44100
    ch = info.channels or 2
    code, raw, err = _run(
        [
            ffmpeg_bin(), "-v", "error", "-i", str(path),
            "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", str(ch), "-ar", str(sr), "pipe:1",
        ]
    )
    if code != 0 or not raw:
        raise RuntimeError(f"ffmpeg could not decode {path}: {err.strip()[:400]}")
    x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    if x.size % ch:
        x = x[: x.size - (x.size % ch)]
    x = x.reshape(-1, ch)
    if ch == 1:
        x = x  # keep (n, 1)
    return x, sr, info


def save(path: str | os.PathLike, x: np.ndarray, sr: int, *,
         subtype: str = "PCM_24", bitrate: str = "320k", dither: bool = True) -> None:
    """Write WAV/FLAC directly; anything else via ffmpeg (MP3, M4A, OGG...).

    Metadata is stripped on purpose: generator tags and C2PA-style container
    fields are the cheapest thing a screening pipeline reads.

    A 16-bit target is dithered with TPDF at a fixed seed before writing, so the
    bit-depth reduction does not add correlated quantisation distortion; 24-bit
    keeps its unchanged float headroom.
    """
    path = str(path)
    ext = Path(path).suffix.lower()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    if subtype == "PCM_16" and dither:
        x = dsp.tpdf_quantize(x, 16, np.random.default_rng(7))

    if ext == ".wav":
        sf.write(path, x, sr, subtype=subtype)
        return
    if ext == ".flac":
        sf.write(path, x, sr, subtype="PCM_24")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = os.path.join(tmp, "render.wav")
        sf.write(tmp_wav, x, sr, subtype="PCM_24")
        args = [ffmpeg_bin(), "-y", "-v", "error", "-i", tmp_wav]
        if ext == ".mp3":
            # CBR 320 kb/s, stereo; -abr 0 keeps the bitrate mode constant and
            # the slowest LAME algorithm quality (compression_level 0) spends it
            # best. Full stereo instead of joint stereo keeps the image untouched
            # at 320.
            args += ["-c:a", "libmp3lame", "-b:a", bitrate, "-abr", "0",
                     "-compression_level", "0", "-joint_stereo", "0",
                     "-ac", "2", "-ar", str(int(sr))]
        elif ext in {".m4a", ".aac"}:
            args += ["-c:a", "aac", "-b:a", bitrate]
        elif ext == ".ogg":
            args += ["-c:a", "libvorbis", "-q:a", "8"]
        args += ["-map_metadata", "-1", "-fflags", "+bitexact"]
        if ext == ".mp3":
            args += ["-write_id3v1", "0", "-id3v2_version", "0", "-write_xing", "0"]
        args += [path]
        code, _, err = _run(args)
        if code != 0:
            raise RuntimeError(f"ffmpeg could not encode {path}: {err.strip()[:400]}")


def strip_all_metadata(path: str) -> list[str]:
    """Rewrite a finished file with no container tags at all, in place.

    Returns the tag keys that were dropped, so the caller can report them.
    """
    ext = Path(path).suffix.lower()
    found = sorted(probe(path).tags)
    tmp = f"{path}.sanitize{ext}"
    args = [ffmpeg_bin(), "-y", "-v", "error", "-i", path, "-map", "0:a:0",
            "-c:a", "copy", "-map_metadata", "-1", "-fflags", "+bitexact"]
    if ext == ".mp3":
        args += ["-write_id3v1", "0", "-id3v2_version", "0", "-write_xing", "0"]
    args += [tmp]
    code, _, err = _run(args)
    if code != 0:
        Path(tmp).unlink(missing_ok=True)
        return found
    os.replace(tmp, path)
    return found


def write_json(path: str, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
