"""Đọc, ghi và đổi tần số lấy mẫu âm thanh. Tín hiệu luôn là float mono trong [-1, 1]."""
from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class UnreadableAudio(ValueError):
    """Tệp không phải âm thanh hoặc bị hỏng."""


def load(source: str | Path | bytes, rate: int) -> np.ndarray:
    """Đọc tệp (hoặc nội dung tệp dạng bytes), trộn về mono và đổi sang `rate`."""
    def handle(): return io.BytesIO(source) if isinstance(source, bytes) else str(source)
    try:
        signal, original = sf.read(handle(), dtype="float64", always_2d=True)
    except sf.LibsndfileError:
        # Điện thoại và trình duyệt hay ghi AAC/Opus, có khi còn đặt nhầm đuôi .wav.
        return _load_compressed(handle(), rate)
    return resample(signal.mean(axis=1), original, rate)


def _load_compressed(handle, rate: int) -> np.ndarray:
    """Đọc M4A, AAC, WebM, WMA... bằng FFmpeg có sẵn trong gói PyAV."""
    parts = []
    try:
        with av.open(handle) as container:
            if not container.streams.audio:
                raise UnreadableAudio("Tệp không có âm thanh")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            for frame in container.decode(audio=0):
                parts += [out.to_ndarray()[0] for out in resampler.resample(frame)]
            parts += [out.to_ndarray()[0] for out in resampler.resample(None)]
    except av.FFmpegError as error:
        raise UnreadableAudio("Không đọc được tệp âm thanh này") from error
    if not parts:
        raise UnreadableAudio("Tệp không có âm thanh")
    return np.concatenate(parts).astype("float64")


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
