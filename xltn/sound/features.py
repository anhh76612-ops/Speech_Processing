"""Đặc trưng âm thanh: thống kê theo thời gian của log-mel, MFCC và các đặc trưng phổ."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import dct

RATE = 22050
FFT = 1024
HOP = 512
MELS = 64
MFCCS = 25
MIN_SAMPLES = RATE // 10


@lru_cache(maxsize=1)
def mel_filters() -> np.ndarray:
    """Dải lọc tam giác cách đều trên thang mel."""
    def to_mel(hz): return 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(to_mel(30), to_mel(RATE / 2), MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    low, center, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    filters = np.maximum(0, np.minimum((bins - low) / (center - low),
                                       (high - bins) / (high - center)))
    return filters / (filters.sum(axis=1, keepdims=True) + 1e-9)


def active_part(signal: np.ndarray) -> np.ndarray:
    """Bỏ phần đệm im lặng: nhiều tệp ESC-50 được chèn số 0 cho đủ 5 giây."""
    count = len(signal) // HOP
    if count < 2:
        return signal
    level = np.abs(signal[: count * HOP].reshape(count, HOP)).max(axis=1)
    kept = np.repeat(level > 0.01 * level.max(), HOP)
    trimmed = signal[: count * HOP][kept]
    return trimmed if len(trimmed) >= 4 * HOP else signal


def extract(signal: np.ndarray) -> np.ndarray:
    """Vector đặc trưng độ dài cố định. `signal` là float mono ở tần số `RATE`."""
    if len(signal) < MIN_SAMPLES:
        raise ValueError("Đoạn âm thanh quá ngắn (cần ít nhất 0,1 giây)")
    peak = np.abs(signal).max()
    if peak < 1e-5:
        raise ValueError("Đoạn âm thanh im lặng")
    full_length = len(signal)
    signal = active_part(signal / peak)
    if len(signal) < FFT + 4 * HOP:
        signal = np.pad(signal, (0, FFT + 4 * HOP - len(signal)))
    frames = np.lib.stride_tricks.sliding_window_view(signal, FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)) ** 2
    bins = np.fft.rfftfreq(FFT, 1 / RATE)

    mel = np.log(power @ mel_filters().T + 1e-8)
    mfcc = dct(mel, type=2, axis=1, norm="ortho")[:, :MFCCS]
    delta = np.gradient(mfcc, axis=0)
    total = power.sum(axis=1) + 1e-12
    centroid = power @ bins / total
    spread = np.sqrt(np.maximum(power @ bins**2 / total - centroid**2, 0))
    cumulative = np.cumsum(power, axis=1) / total[:, None]
    rolloff = bins[(cumulative < 0.85).sum(axis=1).clip(max=len(bins) - 1)]
    flatness = np.exp(np.log(power + 1e-12).mean(axis=1)) / (power.mean(axis=1) + 1e-12)
    crossings = (np.diff(np.signbit(frames), axis=1)).mean(axis=1)
    energy = np.log(total)
    flux = np.r_[0, np.sqrt((np.diff(np.sqrt(power / total[:, None]), axis=0) ** 2).sum(axis=1))]
    spectral = np.stack([centroid, spread, rolloff, flatness, crossings, energy, flux], axis=1)

    # Nhịp điệu: phổ biến điệu của năng lượng, phân biệt gõ cửa, chó sủa với tiếng liên tục.
    envelope = energy - energy.mean()
    modulation = np.abs(np.fft.rfft(envelope, 256))[1:33] / (np.sqrt(len(energy)) * 4)
    parts = [f(mel, axis=0) for f in (np.mean, np.std)]
    parts += [f(mfcc, axis=0) for f in (np.mean, np.std, np.min, np.max)]
    parts += [delta.std(axis=0)]
    parts += [np.percentile(spectral, q, axis=0) for q in (10, 50, 90)]
    parts += [spectral.mean(axis=0), spectral.std(axis=0), modulation,
              [len(signal) / full_length]]
    return np.concatenate(parts)
