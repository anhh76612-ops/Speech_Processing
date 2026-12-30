"""Đọc, ghi và đổi tần số lấy mẫu âm thanh. Tín hiệu luôn là float mono trong [-1, 1]."""
from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

from .config import CONFIG


class UnreadableAudio(ValueError):
    """Tệp không phải âm thanh hoặc bị hỏng."""


def load(source: str | Path | bytes, rate: int) -> np.ndarray:
    """Đọc tệp (hoặc nội dung tệp dạng bytes), trộn về mono và đổi sang `rate`."""
    signal, original = decode(source)
    return resample(signal, original, rate)


def decode(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Giải mã một lần, giữ tần số gốc cho các nhánh phân tích."""
    def handle(): return io.BytesIO(source) if isinstance(source, bytes) else str(source)
    try:
        signal, original = sf.read(handle(), dtype="float64", always_2d=True)
    except sf.LibsndfileError:
        # Điện thoại và trình duyệt hay ghi AAC/Opus, có khi còn đặt nhầm đuôi .wav.
        return _load_compressed(handle())
    return signal.mean(axis=1), original


def _load_compressed(handle) -> tuple[np.ndarray, int]:
    """Đọc M4A, AAC, WebM, WMA... bằng FFmpeg có sẵn trong gói PyAV."""
    parts = []
    try:
        with av.open(handle) as container:
            if not container.streams.audio:
                raise UnreadableAudio("Tệp không có âm thanh")
            rate = container.streams.audio[0].codec_context.sample_rate
            if not rate:
                raise UnreadableAudio("Thiếu tần số lấy mẫu")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            for frame in container.decode(audio=0):
                parts += [out.to_ndarray()[0] for out in resampler.resample(frame)]
            parts += [out.to_ndarray()[0] for out in resampler.resample(None)]
    except av.FFmpegError as error:
        raise UnreadableAudio("Không đọc được tệp âm thanh này") from error
    if not parts:
        raise UnreadableAudio("Tệp không có âm thanh")
    return np.concatenate(parts).astype("float64"), rate


def resample(signal: np.ndarray, original: int, rate: int) -> np.ndarray:
    if original == rate or len(signal) == 0:
        return signal
    factor = gcd(original, rate)
    return resample_poly(signal, rate // factor, original // factor)


def save(target, signal: np.ndarray, rate: int) -> None:
    sf.write(target, np.clip(signal, -1, 1), rate, subtype="PCM_16", format="WAV")


def to_pcm16(signal: np.ndarray) -> bytes:
    return (np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()


def mel_filters(rate: int, fft: int, count: int, low: float, high: float) -> np.ndarray:
    """Dải lọc tam giác cách đều trên thang mel, mỗi hàng có tổng bằng 1."""
    def to_mel(hz): return 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(to_mel(low), to_mel(high), count + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(fft, 1 / rate)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    filters = np.maximum(0, np.minimum((bins - left) / (center - left),
                                       (right - bins) / (right - center)))
    return filters / (filters.sum(axis=1, keepdims=True) + 1e-9)


def pad_with_noise(signal: np.ndarray, rate: int, seconds: float) -> np.ndarray:
    """Thêm khoảng lặng hai đầu, to bằng phần nhỏ nhất của chính bản ghi.

    PocketSphinx hay bỏ mất từ cuối khi bản ghi dừng ngay sau tiếng nói.
    """
    size = rate // 50
    if len(signal) < size:
        return signal
    frames = signal[: len(signal) // size * size].reshape(-1, size)
    quiet = np.percentile(np.sqrt((frames**2).mean(axis=1)), 5)
    quiet = max(quiet, 1e-4 * np.abs(signal).max())
    noise = np.random.default_rng(0).normal(0, quiet, (2, round(seconds * rate)))
    return np.concatenate([noise[0], signal, noise[1]])


def trim_silence(signal: np.ndarray, rate: int, margin: float = 0.15) -> np.ndarray:
    """Cắt khoảng lặng ở hai đầu theo năng lượng khung 20 ms, chừa lại `margin` giây.

    Ngưỡng nằm giữa nền nhiễu (phân vị 10%) và phần to nhất (phân vị 95%) trên thang dB.
    """
    size = rate // 50
    count = len(signal) // size
    if count < 10:
        return signal
    frames = signal[: count * size].reshape(count, size)
    frames = frames - frames.mean(axis=1, keepdims=True)
    level = 10 * np.log10((frames**2).mean(axis=1) + 1e-10)
    floor, top = np.percentile(level, [10, 95])
    if top - floor < 6:
        return signal
    active = level > floor + 0.35 * (top - floor)
    # Bỏ các xung lẻ (tiếng bấm máy): cần ít nhất 3 khung liền nhau.
    runs = np.convolve(active, np.ones(3), "valid") == 3
    voiced = np.flatnonzero(runs)
    if len(voiced) == 0:
        return signal
    pad = int(margin * rate)
    return signal[max(0, voiced[0] * size - pad): (voiced[-1] + 3) * size + pad]


def denoise(signal: np.ndarray, rate: int) -> np.ndarray:
    """Lọc thông cao bỏ ù trầm và khử nhiễu nền thích ứng bằng lọc Wiener trên STFT.

    Chỉ tác động mạnh khi bản ghi có nền nhiễu rõ rệt; giữ nguyên bản ghi đã sạch để tránh méo âm.
    """
    settings = CONFIG.get("denoise", {})
    if not settings.get("enabled", True) or len(signal) < rate // 10:
        return signal

    x = np.asarray(signal, dtype=np.float64)
    highpass_hz = float(settings.get("highpass_hz", 80))
    if 0 < highpass_hz < rate / 2 and len(x) > 15:
        sos = butter(4, highpass_hz / (rate / 2), btype="highpass", output="sos")
        x = sosfiltfilt(sos, x)

    nperseg = max(64, int(2 ** round(np.log2(rate * 0.025))))
    if len(x) < nperseg * 4:
        return x.astype(signal.dtype, copy=False)

    noverlap = nperseg // 2
    _, _, spectrum = stft(x, fs=rate, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(spectrum) ** 2
    frame_energy = power.mean(axis=0)

    quiet_count = max(2, int(len(frame_energy) * 0.15))
    quiet_idx = np.argsort(frame_energy)[:quiet_count]
    noise_level = float(np.median(frame_energy[quiet_idx]))
    speech_level = float(np.percentile(frame_energy, 90))
    skip_snr = float(settings.get("skip_above_snr_db", 30.0))
    if noise_level <= 1e-12:
        return x.astype(signal.dtype, copy=False)
    dynamic_db = 10 * np.log10((speech_level + 1e-12) / (noise_level + 1e-12))
    # Cần vừa có khoảng nghỉ để ước lượng nền nhiễu (>= 3 dB), vừa chưa quá sạch (< skip_snr).
    if dynamic_db < 3.0 or dynamic_db >= skip_snr:
        return x.astype(signal.dtype, copy=False)

    noise_power = np.median(power[:, quiet_idx], axis=1, keepdims=True)
    strength = float(settings.get("strength", 1.2))
    floor = float(settings.get("floor", 0.2))
    gain = np.maximum(floor, (power - strength * noise_power) / (power + 1e-12))
    if gain.shape[1] >= 3:
        padded = np.pad(gain, ((0, 0), (1, 1)), mode="edge")
        gain = 0.25 * padded[:, :-2] + 0.5 * padded[:, 1:-1] + 0.25 * padded[:, 2:]

    _, cleaned = istft(spectrum * gain, fs=rate, nperseg=nperseg, noverlap=noverlap)
    return cleaned[:len(signal)].astype(signal.dtype, copy=False)
