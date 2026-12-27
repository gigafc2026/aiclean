"""Small, dependency-light DSP helpers shared by the analyser and the repair chain.

Everything here works on float64 numpy arrays shaped (samples,) or (samples, channels).
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d

N_FFT = 4096
HOP = 1024
EPS = 1e-20


def window(n: int) -> np.ndarray:
    """Periodic Hann window (correct for overlap-add)."""
    return signal.get_window("hann", n, fftbins=True)


def to_db(power: np.ndarray, floor: float = -200.0) -> np.ndarray:
    """Power -> dB, with a floor so log() never explodes."""
    return np.maximum(10.0 * np.log10(np.maximum(power, 10.0 ** (floor / 10.0))), floor)


def stft(x: np.ndarray, sr: int, n_fft: int = N_FFT, hop: int = HOP):
    """Short-time Fourier transform of a mono signal.

    Returns (S[frames, bins] complex, freqs[bins] in Hz).
    The signal is zero-padded so every sample belongs to a whole frame.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = window(n_fft)
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))
    frames = 1 + (x.shape[0] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    S = np.fft.rfft(x[idx] * win, axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return S, freqs


def istft(S: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    """Weighted overlap-add inverse of :func:`stft`."""
    win = window(n_fft)
    frames = S.shape[0]
    y = np.zeros((frames - 1) * hop + n_fft)
    wsum = np.zeros_like(y)
    w2 = win ** 2
    for i in range(frames):
        seg = np.fft.irfft(S[i], n=n_fft) * win
        a = i * hop
        y[a:a + n_fft] += seg
        wsum[a:a + n_fft] += w2
    y /= np.maximum(wsum, 1e-8)
    return y[:length]


def smooth_db(values: np.ndarray, bins: int) -> np.ndarray:
    bins = max(3, int(bins) | 1)
    return uniform_filter1d(values, bins, mode="nearest")


def bin_width(freqs: np.ndarray) -> float:
    return float(freqs[1] - freqs[0])


def envelope(x: np.ndarray, sr: int, attack_ms: float = 15.0, release_ms: float = 140.0) -> np.ndarray:
    """Fast-attack / slow-release amplitude follower, normalised to its own 95th percentile."""
    a = np.abs(x)
    if a.ndim > 1:
        a = a.max(axis=1)
    n = max(3, int(attack_ms * sr / 1000.0))
    peak = maximum_filter1d(a, size=n, origin=-(n // 2), mode="nearest")
    # one-pole release, implemented as an IIR low pass on the rectified peak signal
    tau = max(1.0, release_ms * sr / 1000.0)
    alpha = np.exp(-1.0 / tau)
    b, a_coef = [1.0 - alpha], [1.0, -alpha]
    env = signal.lfilter(b, a_coef, peak)
    ref = np.percentile(env, 95) if env.size else 0.0
    if ref <= 1e-12:
        return np.zeros_like(env)
    return np.clip(env / ref, 0.0, 1.0)


def highpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = sr / 2.0
    if cutoff_hz <= 0 or cutoff_hz >= nyq * 0.9:
        return x
    sos = signal.butter(order, cutoff_hz / nyq, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def notch(x: np.ndarray, sr: int, freq_hz: float, bandwidth_hz: float) -> np.ndarray:
    """Zero-phase notch (Q derived from the requested bandwidth)."""
    nyq = sr / 2.0
    bandwidth_hz = max(20.0, min(bandwidth_hz, 400.0))
    if freq_hz <= 20 or freq_hz >= nyq * 0.98:
        return x
    q = float(np.clip(freq_hz / bandwidth_hz, 8.0, 90.0))
    b, a = signal.iirnotch(freq_hz / nyq, q)
    sos = signal.tf2sos(b, a)
    return signal.sosfiltfilt(sos, x, axis=0)


def phase_decorrelate(x: np.ndarray, sr: int, rng: np.random.Generator,
                      stages: int = 8, f_lo: float = 150.0,
                      f_hi: float | None = None, lfo_min_hz: float = 0.1,
                      lfo_max_hz: float = 0.5, sweep_oct: float = 0.5,
                      block_s: float = 0.05) -> np.ndarray:
    """Cascade of first-order all-pass stages whose corners drift very slowly.

    Each stage is H(z) = (a + z^-1) / (1 + a z^-1). For any stable coefficient
    |H| == 1, so the magnitude spectrum, loudness and tonal balance are not
    touched. ``a`` is derived from a corner frequency that is swept by an LFO
    at ``lfo_min_hz``..``lfo_max_hz`` by +/- ``sweep_oct`` octaves, which makes
    the inter-frequency phase relationship move without any level change.

    Coefficients are updated per short block and the all-pass state carries
    across blocks, so no clicks are introduced by the modulation.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    if n == 0 or x.size == 0:
        return x[:, 0] if squeeze else x
    nyq = sr / 2.0
    if f_hi is None:
        f_hi = min(12000.0, sr * 0.40)
    f_lo = float(np.clip(f_lo, 20.0, max(21.0, f_hi * 0.8)))
    centers = np.geomspace(f_lo, max(f_hi, f_lo * 1.01), max(1, int(stages)))
    t = np.arange(n, dtype=np.float64) / sr
    block = max(1, int(block_s * sr))
    y = x.copy()
    for fc in centers:
        rate = float(rng.uniform(lfo_min_hz, lfo_max_hz))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        lfo = np.sin(2.0 * np.pi * rate * t + phase)
        corner = np.clip(fc * 2.0 ** (sweep_oct * lfo), 20.0, nyq * 0.45)
        # first-order all-pass coefficient for corner = phase -90 deg
        a_t = (np.tan(np.pi * corner / sr) - 1.0) / (np.tan(np.pi * corner / sr) + 1.0)
        a_t = np.clip(a_t, -0.995, 0.995)
        zi = np.zeros((1, n_ch))
        out = np.empty_like(y)
        for start in range(0, n, block):
            end = min(n, start + block)
            a = float(a_t[(start + end) // 2])
            seg, zi = signal.lfilter([a, 1.0], [1.0, a], y[start:end], axis=0, zi=zi)
            out[start:end] = seg
        y = out
    return y[:, 0] if squeeze else y


def micro_warp(x: np.ndarray, sr: int, rng: np.random.Generator,
               speed_min_pct: float = 0.15, speed_max_pct: float = 0.30,
               cycle_min_s: float = 8.0, cycle_max_s: float = 12.0
               ) -> tuple[np.ndarray, dict]:
    """Slow sinusoidal resampling that moves playback speed by a fraction of a percent.

    The read position follows ``src(t) = t + disp(t)`` with
    ``d(src)/dt = 1 + depth * sin(2*pi*t/cycle + phase)``, so the speed swings
    between ``1 - depth`` and ``1 + depth`` over one slow cycle (8-12 s by
    default). Depth is drawn from ``speed_min_pct``..``speed_max_pct``. The
    output keeps the input length; both edges stay aligned because the drift is
    removed with a linear ramp. A 12-tap Lanczos interpolation (normalised at
    the clamped edges) keeps the 10-20 kHz band intact; a cubic kernel would
    low-pass it. Both channels share one time map, so the stereo image holds.

    A pitch change of 0.15-0.3% (about 3-5 cents) is too small to hear as out of
    tune, but it breaks the block/frame sync a watermark decoder relies on.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    empty = {"speed_pct": 0.0, "cycle_s": 0.0, "max_shift_ms": 0.0}
    if n < 2 or n / sr < 0.05:
        return (x[:, 0] if squeeze else x), empty
    lo, hi = sorted((float(speed_min_pct), float(speed_max_pct)))
    speed_pct = float(rng.uniform(lo, hi))
    c_lo, c_hi = sorted((float(cycle_min_s), float(cycle_max_s)))
    cycle_s = float(rng.uniform(max(0.1, c_lo), max(0.1, c_hi)))
    depth = speed_pct / 100.0
    t = np.arange(n, dtype=np.float64) / sr
    omega = 2.0 * np.pi / cycle_s
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    disp = (depth / omega) * (np.cos(phase) - np.cos(omega * t + phase))
    # remove the net drift so the read position starts and ends on the file edge
    disp -= np.linspace(0.0, float(disp[-1]), n)
    src = (t + disp) * sr
    out = _lanczos_read(x, src)
    info = {
        "speed_pct": round(speed_pct, 3),
        "cycle_s": round(cycle_s, 2),
        "max_shift_ms": round(float(np.max(np.abs(disp))) * 1000.0, 2),
    }
    return (out[:, 0] if squeeze else out), info


def _lanczos_read(x: np.ndarray, src: np.ndarray, taps: int = 6) -> np.ndarray:
    """Fractional read with a 2*taps Lanczos kernel, normalised per sample.

    Unlike a cubic polynomial the sinc kernel does not roll off the top octave,
    so a sub-percent speed change keeps the bandwidth it started with. The
    weights are normalised so clamping at the file edges cannot dip the level.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    src = np.clip(np.asarray(src, dtype=np.float64), 0.0, n - 1.0)
    i0 = np.floor(src).astype(np.int64)
    frac = src - i0
    taps = max(2, int(taps))
    out = np.empty_like(x)
    for ch in range(n_ch):
        col = x[:, ch]
        acc = np.zeros(n)
        wsum = np.zeros(n)
        for tap in range(-taps + 1, taps + 1):
            d = frac - tap
            w = np.sinc(d) * np.sinc(d / taps)
            acc += w * col[np.clip(i0 + tap, 0, n - 1)]
            wsum += w
        out[:, ch] = acc / np.maximum(wsum, 1e-9)
    return out[:, 0] if squeeze else out


def harmonic_hf(x: np.ndarray, sr: int, rng: np.random.Generator,
                source_lo: float = 3000.0, source_hi: float = 7000.0,
                out_lo: float = 7000.0, out_hi: float | None = None,
                drive_range: tuple[float, float] = (1.4, 2.0),
                asymmetry_range: tuple[float, float] = (0.35, 0.60),
                oversample: int = 2) -> tuple[np.ndarray, dict]:
    """Light asymmetric waveshaping of the 3-7 kHz band, band-passed to 7-16 kHz.

    The source band is normalised per channel and driven through
    ``w = tanh(drive*s) + asymmetry * tanh(drive*s)^2``. The odd term makes
    odd harmonics (3f, 5f, ...), the squared term makes even harmonics
    (2f, 4f, ...). The result is band-passed to ``out_lo``..``out_hi`` and
    returned at the input length. Because every partial in the source comes
    from the instrument or voice, the new HF partials are integer multiples
    of that same fundamental instead of unrelated noise.

    Two-times oversampling keeps the shaping harmonics from folding back into
    the audible band before the output filter removes them. Both channels use
    the same drive and asymmetry, so the stereo image holds.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    nyq = sr / 2.0
    if out_hi is None:
        out_hi = min(16000.0, sr * 0.45)
    src_lo = max(100.0, float(source_lo))
    src_hi = min(float(source_hi), nyq * 0.95)
    dst_lo = max(src_lo + 100.0, float(out_lo))
    dst_hi = min(float(out_hi), sr * 0.45)
    d_lo, d_hi = sorted(drive_range)
    drive = float(rng.uniform(d_lo, d_hi))
    a_lo, a_hi = sorted(asymmetry_range)
    asymmetry = float(rng.uniform(a_lo, a_hi))
    info = {"drive": round(drive, 2), "asymmetry": round(asymmetry, 2),
            "source_hz": (round(src_lo, 1), round(src_hi, 1)),
            "out_hz": (round(dst_lo, 1), round(dst_hi, 1)),
            "source_rms": []}
    out = np.zeros_like(x)
    if n < 64 or src_hi <= src_lo or dst_hi <= dst_lo * 1.02:
        return (out[:, 0] if squeeze else out), info

    src_sos = signal.butter(4, [src_lo / nyq, src_hi / nyq],
                            btype="bandpass", output="sos")
    os_fac = max(1, int(oversample))
    nyq_os = sr * os_fac / 2.0
    dst_sos = signal.butter(6, [dst_lo / nyq_os, dst_hi / nyq_os],
                            btype="bandpass", output="sos")
    for ch in range(n_ch):
        band = signal.sosfiltfilt(src_sos, x[:, ch])
        ref = float(np.sqrt(np.mean(band ** 2)))
        info["source_rms"].append(ref)
        if ref <= 1e-12:
            continue
        s = band / ref * 0.3
        up = signal.resample_poly(s, os_fac, 1) if os_fac > 1 else s
        odd = np.tanh(drive * up)
        shaped = odd + asymmetry * (odd * odd - float(np.mean(odd * odd)))
        shaped = signal.sosfiltfilt(dst_sos, shaped)
        down = signal.resample_poly(shaped, 1, os_fac) if os_fac > 1 else shaped
        if down.size < n:
            down = np.pad(down, (0, n - down.size))
        out[:, ch] = down[:n]
    return (out[:, 0] if squeeze else out), info


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS pink noise (Paul Kellet's 3-pole filter), for room tone."""
    w = rng.standard_normal(n + 64)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    y = signal.lfilter(b, a, w)[64:]
    rms = float(np.sqrt(np.mean(y ** 2))) or 1.0
    return y / rms


def band_sbr(x: np.ndarray, sr: int, rng: np.random.Generator,
             source_hz: tuple[float, float] = (3000.0, 7000.0),
             out_hz: tuple[float, float] = (7000.0, 16000.0),
             depth_db: float = -16.0, max_harmonic: int = 4,
             tilt_db_oct: float = 3.0, phase_jitter: float = 0.12,
             n_fft: int = 2048, hop: int = 512,
             block_frames: int = 256) -> tuple[np.ndarray, dict]:
    """Spectral band replication by phase-locked harmonic stacking.

    Every analysed frame has its ``source_hz`` band transposed up by whole
    harmonics (2f, 3f, 4f). A partial at phase ``p`` lands at ``k*p``, so all
    new partials keep the phase relationship of the source: unlike random-phase
    SBR or a noise bed, they stay locked to the instrument. Each frame is then
    scaled so the new band sits ``depth_db`` under the source band *in that
    frame*, which makes the HF follow note attacks and decays. Energy falls
    with ``tilt_db_oct`` per octave above the boundary, like a real spectrum
    does, and a small per-frame phase jitter keeps the top from sounding like a
    flange.

    The frames are streamed with overlap-add, so long files never hold the whole
    spectrogram in memory. Returns the HF layer only (same length as the input);
    the caller mixes it.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    nyq = sr / 2.0
    slo = max(50.0, float(source_hz[0]))
    shi = min(float(source_hz[1]), nyq * 0.95)
    dlo = max(slo + 100.0, float(out_hz[0]))
    dhi = min(float(out_hz[1]), sr * 0.45)
    gain = 10.0 ** (float(depth_db) / 20.0)
    info = {"source_hz": (round(slo, 1), round(shi, 1)),
            "out_hz": (round(dlo, 1), round(dhi, 1)),
            "harmonics": 0, "tilt_db_oct": tilt_db_oct,
            "phase_jitter": phase_jitter, "drive": None, "asymmetry": None}
    out = np.zeros_like(x)
    if n < n_fft or shi <= slo or dhi <= dlo * 1.02:
        return (out[:, 0] if squeeze else out), info

    win = window(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_hz = float(freqs[1] - freqs[0])
    src_bins = np.where((freqs >= slo) & (freqs <= shi))[0]
    if src_bins.size < 2:
        return (out[:, 0] if squeeze else out), info
    anchor = max(dlo, 1.0)
    plans: list[tuple[int, np.ndarray]] = []
    for k in range(2, max(2, int(max_harmonic)) + 1):
        dst = np.rint(k * freqs[src_bins] / bin_hz).astype(np.int64)
        keep = (dst < freqs.size) & (freqs[np.clip(dst, 0, freqs.size - 1)] >= dlo) \
            & (freqs[np.clip(dst, 0, freqs.size - 1)] <= dhi)
        if not keep.any():
            continue
        src_sel = src_bins[keep]
        dst = dst[keep]
        # higher harmonics are weaker; the tilt shapes the band like a real top end
        w = (1.0 / (k - 0.35)) * 10.0 ** (-tilt_db_oct *
                                          np.log2(np.maximum(freqs[dst], anchor) / anchor) / 20.0)
        plans.append((k, src_sel, dst, w))
    info["harmonics"] = len(plans) + 1
    if not plans:
        return (out[:, 0] if squeeze else out), info

    pad = n_fft // 2
    total = n + 2 * pad + n_fft
    xp = np.pad(x, ((pad, total - pad - n), (0, 0)), mode="reflect")
    frames = 1 + (xp.shape[0] - n_fft) // hop
    acc = np.zeros((total + n_fft, n_ch))
    wsum = np.zeros((total + n_fft, n_ch))
    width = (win ** 2)[:, None]

    for start in range(0, frames, int(block_frames)):
        stop = min(frames, start + int(block_frames))
        idx = np.arange(n_fft)[None, :] + hop * np.arange(start, stop)[:, None]
        S = np.fft.rfft(xp[idx] * win[None, :, None], axis=1)   # (frames, bins, ch)
        mag = np.abs(S)
        ph = np.angle(S)
        hf = np.zeros_like(S)
        jitter = rng.standard_normal((S.shape[0], 1, 1)) * float(phase_jitter)
        src_rms = np.sqrt(np.sum(mag[:, src_bins, :] ** 2, axis=1))  # (frames, ch)
        for k, src_sel, dst, w in plans:
            hf[:, dst, :] += (mag[:, src_sel, :] * w[None, :, None]
                              * np.exp(1j * (k * ph[:, src_sel, :] + jitter)))
        hf_rms = np.sqrt(np.sum(np.abs(hf[:, src_bins[0]:, :]) ** 2, axis=1))
        scale = np.where(hf_rms > 1e-12, src_rms / np.maximum(hf_rms, 1e-12), 0.0)
        seg = np.fft.irfft(hf * scale[:, None, :], n=n_fft, axis=1) * win[None, :, None]
        for j in range(seg.shape[0]):
            a = hop * (start + j)
            acc[a:a + n_fft] += seg[j]
            wsum[a:a + n_fft] += width
    acc /= np.maximum(wsum, 1e-8)
    out = acc[pad:pad + n]

    # the frame-relative scale above cannot know the STFT-to-time factor, so
    # the layer is matched to the source band in the time domain afterwards:
    # depth is then exact, while the per-frame following stays intact. The
    # layer contains only the transposed band, so its raw RMS is the destination
    # level; filtering it again would add the edge rolloff of a second filter.
    src_sos = signal.butter(4, [slo / nyq, shi / nyq], btype="bandpass", output="sos")
    for ch in range(n_ch):
        cur = float(np.sqrt(np.mean(out[:, ch] ** 2)))
        want = float(np.sqrt(np.mean(signal.sosfiltfilt(src_sos, x[:, ch]) ** 2))) * gain
        if cur > 1e-12 and want > 0:
            out[:, ch] *= want / cur
    return (out[:, 0] if squeeze else out), info


def declip(x: np.ndarray, sr: int, threshold: float = 0.999) -> tuple[np.ndarray, int]:
    """Rebuild flat-topped clipped runs with a cubic Hermite bridge.

    Only samples sitting at the ceiling and surrounded by other clipped samples
    are replaced; their value and slope come from the unclipped neighbours, so
    a flat top becomes a rounded peak instead of a square one. Returns the
    number of rebuilt runs, which the caller reports.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    y = x.copy()
    runs = 0
    for ch in range(x.shape[1]):
        col = x[:, ch]
        clipped = np.abs(col) >= threshold
        if not clipped.any():
            continue
        padded = np.concatenate(([False], clipped, [False]))
        edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
        for a, b in zip(edges[0::2], edges[1::2]):
            if b - a < 2 or a == 0 or b >= col.size:
                continue
            left, right = col[a - 1], col[b]
            span = b - a
            # tangents are slopes per sample, scaled to the span the bridge covers
            slope_l = (col[a - 1] - col[max(0, a - 2)]) * span
            slope_r = (col[min(col.size - 1, b + 1)] - col[b]) * span
            u = np.arange(1, span + 1, dtype=np.float64) / (span + 1)
            h00 = 2 * u ** 3 - 3 * u ** 2 + 1
            h10 = u ** 3 - 2 * u ** 2 + u
            h01 = -2 * u ** 3 + 3 * u ** 2
            h11 = u ** 3 - u ** 2
            y[a:b, ch] = (h00 * left + h10 * slope_l + h01 * right + h11 * slope_r)
            runs += 1
    return (y[:, 0] if squeeze else y), runs


def resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if target_sr == sr:
        return x
    g = np.gcd(int(sr), int(target_sr))
    # Kaiser beta 10 / 64-tap-per-phase kernel and line padding: a steeper
    # anti-alias than the scipy default, without edge transients
    return signal.resample_poly(x, target_sr // g, sr // g, axis=0,
                                window=("kaiser", 10.0), padtype="line")


def tpdf_quantize(x: np.ndarray, bits: int = 16,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Add triangular (TPDF) dither of +/-1 LSB, then quantise to ``bits``.

    The dither is the difference of two independent uniform values, which
    gives a triangular probability density on (-1, 1) LSB. The quantiser step
    is q = 2^(1-bits), so 16-bit dither sits about -98 dBFS RMS.
    """
    x = np.asarray(x, dtype=np.float64)
    if rng is None:
        rng = np.random.default_rng()
    q = 2.0 ** (1 - int(bits))
    dither = (rng.random(x.shape) - rng.random(x.shape)) * q
    return np.clip(np.round((x + dither) / q) * q, -1.0, 1.0 - q)


def sample_rate_cycle(x: np.ndarray, sr: int, rng: np.random.Generator,
                      rates: tuple[int, ...] = (48000, 40000, 44100),
                      bits: int = 16,
                      content_bw_hz: float | None = None) -> tuple[np.ndarray, dict]:
    """Pass audio through non-integer sample-rate hops and back to ``sr``.

    Each intermediate stop is resampled, then dithered with TPDF and
    requantised to ``bits``. The last hop returns to the source rate without
    an extra integer quantiser so the caller's float pipeline keeps its
    headroom. The length in samples is preserved at every hop, so the output
    has the same duration as the input.

    Neural audio codecs (EnCodec, DAC, ...) leave quantisation traces tied to
    their own 24/32/48 kHz grids. Going through unrelated grids and randomising
    the low bits at each stop removes that grid signature.

    When ``content_bw_hz`` is given, intermediate stops whose Nyquist is below
    that bandwidth (plus a 250 Hz guard margin) are skipped, so the cycle never
    cuts content the source already had. ``info["skipped_hz"]`` lists them.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, n_ch = x.shape
    q = 2.0 ** (1 - int(bits))
    dither_rms_dbfs = round(float(20.0 * np.log10(q / np.sqrt(6.0))), 2)
    chain = [int(sr)]
    skipped: list[int] = []
    guard_hz = 250.0
    needed_nyq = None
    if content_bw_hz is not None and content_bw_hz > 0:
        needed_nyq = min(float(sr) / 2.0, float(content_bw_hz) + guard_hz)
    for r in rates:
        r = int(r)
        if r <= 0:
            continue
        if needed_nyq is not None and r / 2.0 < needed_nyq:
            if r not in skipped:
                skipped.append(r)
            continue
        if r != chain[-1]:
            chain.append(r)
    if chain[-1] != int(sr):
        chain.append(int(sr))
    info = {"chain_hz": chain, "skipped_hz": skipped, "dither_bits": int(bits),
            "dither_rms_dbfs": dither_rms_dbfs}
    if len(chain) < 2 or n == 0 or x.size == 0:
        return (x[:, 0] if squeeze else x), info

    y = x
    for i in range(1, len(chain)):
        sr_in, sr_out = chain[i - 1], chain[i]
        last = i == len(chain) - 1
        n_out = n if last else max(1, int(round(y.shape[0] * sr_out / sr_in)))
        seg = resample(y, sr_in, sr_out)
        if seg.shape[0] > n_out:
            seg = seg[:n_out]
        elif seg.shape[0] < n_out:
            need = n_out - seg.shape[0]
            if seg.size:
                pad = np.repeat(seg[-1:], need, axis=0)
            else:
                pad = np.zeros((need, n_ch))
            seg = np.concatenate([seg, pad], axis=0)
        if not last:
            seg = tpdf_quantize(seg, bits, rng)
        y = seg
    return (y[:, 0] if squeeze else y), info


def f0_estimate(x: np.ndarray, sr: int) -> float | None:
    """Crude autocorrelation pitch estimate over 60-400 Hz, used only for context."""
    seg = np.asarray(x[: min(len(x), sr * 2)], dtype=np.float64)
    if seg.ndim > 1:
        seg = seg.mean(axis=1)
    seg = seg - seg.mean()
    if seg.size < sr // 4 or np.max(np.abs(seg)) < 1e-9:
        return None
    ac = np.correlate(seg, seg, mode="full")[seg.size - 1:]
    ac = ac / (ac[0] + EPS)
    lo, hi = int(sr / 400.0), min(int(sr / 60.0), ac.size - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / lag) if ac[lag] > 0.3 else None
