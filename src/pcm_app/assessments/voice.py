"""Pure-Python acoustic feature extractor for sustained voice phonation (/aa/).

Technical Monitoring Only:
- Uses ONLY Python's standard library (`wave`, `struct`, `math`, `statistics`) — zero FFmpeg
  or paid dependencies required.
- Extracts interpretable acoustic features (F0, local jitter, local shimmer, loudness RMS dB,
  estimated SNR dB, and voice stability ratio) plus capture quality gating.
- Does NOT diagnose Parkinson's disease or compute clinical severity scores.
- Includes a deterministic synthetic voice WAV generator for automated tests without patients.
"""

import io
import math
import random
import struct
import wave
from dataclasses import dataclass
from statistics import mean

VOICE_PIPELINE_VERSION = "voice_v1.0"
MIN_DURATION_SEC = 1.5
MIN_RMS_DB = -42.0
MIN_VOICE_STABILITY_RATIO = 0.35
MIN_F0_HZ = 70.0
MAX_F0_HZ = 350.0


@dataclass(frozen=True)
class VoiceMetrics:
    duration_sec: float
    rms_db: float
    snr_db: float
    f0_mean_hz: float
    jitter_local_pct: float
    shimmer_local_pct: float
    voice_stability_ratio: float
    quality_flag: str
    pipeline_version: str = VOICE_PIPELINE_VERSION

    def as_measurement_rows(self) -> list[tuple[str, float, str]]:
        return [
            ("duration_sec", round(self.duration_sec, 2), "sec"),
            ("rms_db", round(self.rms_db, 2), "dBFS"),
            ("snr_db", round(self.snr_db, 2), "dB"),
            ("f0_mean_hz", round(self.f0_mean_hz, 2), "Hz"),
            ("jitter_local_pct", round(self.jitter_local_pct, 3), "pct"),
            ("shimmer_local_pct", round(self.shimmer_local_pct, 3), "pct"),
            ("voice_stability_ratio", round(self.voice_stability_ratio, 4), "ratio"),
        ]


def decode_pcm_wav(wav_bytes: bytes) -> tuple[list[float], int]:
    """Decode uncompressed 16-bit PCM WAV bytes into normalized mono float samples [-1, 1]."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frame_count = wf.getnframes()
            raw_frames = wf.readframes(frame_count)
    except wave.Error as exc:
        raise ValueError(f"Unsupported or corrupted WAV audio: {exc}") from exc

    if sample_width != 2:
        raise ValueError("Only 16-bit PCM WAV recordings are supported.")
    if sample_rate < 8000 or sample_rate > 96000:
        raise ValueError(f"Unsupported sample rate: {sample_rate} Hz.")
    if frame_count == 0:
        return [], sample_rate

    total_ints = len(raw_frames) // 2
    unpacked = struct.unpack(f"<{total_ints}h", raw_frames[: total_ints * 2])

    if channels == 1:
        samples = [val / 32768.0 for val in unpacked]
    else:
        samples = [
            sum(unpacked[i : i + channels]) / (channels * 32768.0)
            for i in range(0, len(unpacked) - channels + 1, channels)
        ]
    return samples, sample_rate


def _frame_rms(frame: list[float]) -> float:
    if not frame:
        return 0.0
    return math.sqrt(sum(x * x for x in frame) / len(frame))


def _estimate_frame_period(frame: list[float], sample_rate: int) -> tuple[float | None, float]:
    """Estimate pitch period (seconds) via normalized autocorrelation on one frame."""
    n = len(frame)
    mean_val = sum(frame) / n
    centered = [x - mean_val for x in frame]
    energy = sum(x * x for x in centered)
    if energy <= 1e-9:
        return None, 0.0

    min_lag = max(1, int(sample_rate / MAX_F0_HZ))
    max_lag = min(n // 2, int(sample_rate / MIN_F0_HZ))
    if max_lag <= min_lag:
        return None, 0.0

    best_lag = min_lag
    best_corr = -1.0
    for lag in range(min_lag, max_lag + 1):
        dot = sum(centered[i] * centered[i + lag] for i in range(n - lag))
        corr = dot / energy
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    if best_corr < 0.45:
        return None, best_corr
    return best_lag / float(sample_rate), best_corr


def extract_voice_features(wav_bytes: bytes) -> VoiceMetrics:
    """Compute interpretable acoustic features and quality flags from 16-bit PCM WAV bytes."""
    samples, sample_rate = decode_pcm_wav(wav_bytes)
    duration_sec = len(samples) / float(sample_rate) if sample_rate > 0 else 0.0

    if duration_sec < MIN_DURATION_SEC:
        return VoiceMetrics(
            duration_sec=duration_sec,
            rms_db=-96.0,
            snr_db=0.0,
            f0_mean_hz=0.0,
            jitter_local_pct=0.0,
            shimmer_local_pct=0.0,
            voice_stability_ratio=0.0,
            quality_flag="too_short",
        )

    # Downsample to <= 16 kHz by simple integer decimation for fast pure-Python analysis
    decim = max(1, sample_rate // 16000)
    if decim > 1:
        samples = samples[::decim]
        sample_rate = sample_rate // decim

    overall_rms = _frame_rms(samples)
    rms_db = 20.0 * math.log10(max(overall_rms, 1e-6))

    frame_len = int(sample_rate * 0.03)  # 30 ms frames
    hop_len = int(sample_rate * 0.015)  # 15 ms hop
    frames = [
        samples[i : i + frame_len]
        for i in range(0, len(samples) - frame_len + 1, hop_len)
    ]
    if not frames:
        return VoiceMetrics(
            duration_sec=duration_sec,
            rms_db=rms_db,
            snr_db=0.0,
            f0_mean_hz=0.0,
            jitter_local_pct=0.0,
            shimmer_local_pct=0.0,
            voice_stability_ratio=0.0,
            quality_flag="too_short",
        )

    frame_energies = sorted(_frame_rms(f) for f in frames)
    noise_floor = max(frame_energies[max(0, len(frame_energies) // 10)], 1e-6)
    signal_level = max(frame_energies[int(len(frame_energies) * 0.85)], 1e-6)
    snr_db = max(0.0, 20.0 * math.log10(signal_level / noise_floor))

    periods: list[float] = []
    voiced_amps: list[float] = []
    for frame in frames:
        f_rms = _frame_rms(frame)
        if f_rms < 0.008:
            continue
        period, _corr = _estimate_frame_period(frame, sample_rate)
        if period is not None:
            periods.append(period)
            # Measure RMS over an exact integer number of pitch cycles to avoid
            # rectangular window-edge oscillation on steady tones.
            period_samples = max(1, round(period * sample_rate))
            n_cycles = max(1, len(frame) // period_samples)
            cycle_slice = frame[: n_cycles * period_samples]
            voiced_amps.append(_frame_rms(cycle_slice))

    stability_ratio = len(periods) / float(len(frames))

    if rms_db < MIN_RMS_DB or stability_ratio < MIN_VOICE_STABILITY_RATIO or len(periods) < 4:
        return VoiceMetrics(
            duration_sec=duration_sec,
            rms_db=rms_db,
            snr_db=snr_db,
            f0_mean_hz=0.0,
            jitter_local_pct=0.0,
            shimmer_local_pct=0.0,
            voice_stability_ratio=stability_ratio,
            quality_flag="low_signal_or_noisy",
        )

    mean_period = mean(periods)
    f0_mean_hz = (1.0 / mean_period) if mean_period > 0 else 0.0

    period_diffs = [abs(periods[i] - periods[i - 1]) for i in range(1, len(periods))]
    jitter_local_pct = (mean(period_diffs) / mean_period) * 100.0 if mean_period > 0 else 0.0

    mean_amp = mean(voiced_amps)
    amp_diffs = [abs(voiced_amps[i] - voiced_amps[i - 1]) for i in range(1, len(voiced_amps))]
    shimmer_local_pct = (mean(amp_diffs) / mean_amp) * 100.0 if mean_amp > 0 else 0.0

    return VoiceMetrics(
        duration_sec=duration_sec,
        rms_db=rms_db,
        snr_db=snr_db,
        f0_mean_hz=f0_mean_hz,
        jitter_local_pct=jitter_local_pct,
        shimmer_local_pct=shimmer_local_pct,
        voice_stability_ratio=stability_ratio,
        quality_flag="valid",
    )


def generate_synthetic_voice_wav(
    *,
    duration_sec: float = 3.0,
    sample_rate: int = 16000,
    f0_hz: float = 150.0,
    amplitude: float = 0.4,
    pitch_wobble_pct: float = 0.0,
    amp_wobble_pct: float = 0.0,
    noise_level: float = 0.0,
    seed: int = 42,
) -> bytes:
    """Generate deterministic 16-bit PCM WAV bytes for technical tests (not clinical audio)."""
    rng = random.Random(seed)
    n_samples = int(duration_sec * sample_rate)
    phase = 0.0
    pcm_values: list[int] = []

    for i in range(n_samples):
        t = i / float(sample_rate)
        # Slow modulation simulates pitch/amplitude instability for testing jitter/shimmer
        inst_f0 = f0_hz * (1.0 + (pitch_wobble_pct / 100.0) * math.sin(2.0 * math.pi * 6.0 * t))
        inst_amp = amplitude * (1.0 + (amp_wobble_pct / 100.0) * math.sin(2.0 * math.pi * 5.0 * t))
        phase += 2.0 * math.pi * inst_f0 / float(sample_rate)

        # Fundamental + mild 2nd harmonic resembles simple vowel phonation
        sample = inst_amp * (0.75 * math.sin(phase) + 0.25 * math.sin(2.0 * phase))
        if noise_level > 0.0:
            sample += rng.uniform(-noise_level, noise_level)
        clamped = max(-0.99, min(0.99, sample))
        pcm_values.append(int(clamped * 32767))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm_values)}h", *pcm_values))
    return buf.getvalue()
