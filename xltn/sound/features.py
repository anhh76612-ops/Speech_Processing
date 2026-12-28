"""Đặc trưng âm thanh: thống kê theo thời gian của log-mel, MFCC và các đặc trưng phổ."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import dct

from .. import audio
from ..config import CONFIG

SETTINGS = CONFIG["sound"]
RATE, FFT, HOP = SETTINGS["rate"], SETTINGS["fft"], SETTINGS["hop"]
MIN_SAMPLES = RATE // 10
CLIP_FRAMES = round(SETTINGS["clip_seconds"] * RATE / HOP)


@lru_cache(maxsize=1)
def _filters() -> np.ndarray:
    return audio.mel_filters(RATE, FFT, SETTINGS["mel_filters"], SETTINGS["mel_low_hz"], RATE / 2)


def active_part(signal: np.ndarray) -> np.ndarray:
    """Bỏ phần đệm im lặng: nhiều tệp ESC-50 được chèn số 0 cho đủ 5 giây."""
    count = len(signal) // HOP
    if count < 2:
        return signal
    level = np.abs(signal[: count * HOP].reshape(count, HOP)).max(axis=1)
    kept = np.repeat(level > 0.01 * level.max(), HOP)
    trimmed = signal[: count * HOP][kept]
    return trimmed if len(trimmed) >= 4 * HOP else signal


def prepare(signal: np.ndarray) -> np.ndarray:
    """Kiểm tra, đưa về biên độ 1 và bỏ phần đệm im lặng."""
    if len(signal) < MIN_SAMPLES:
        raise ValueError("Đoạn âm thanh quá ngắn (cần ít nhất 0,1 giây)")
    peak = np.abs(signal).max()
    if peak < 1e-5:
        raise ValueError("Đoạn âm thanh im lặng")
    signal = active_part(signal / peak)
    return np.pad(signal, (0, max(0, FFT + 4 * HOP - len(signal))))


def log_mel(signal: np.ndarray) -> np.ndarray:
    """Phổ log-mel (số dải, số khung) float32, đầu vào của mạng CNN."""
    frames = np.lib.stride_tricks.sliding_window_view(prepare(signal), FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)) ** 2
    mel = np.log(power @ _filters().T + 1e-6)
    return ((mel - mel.mean()) / (mel.std() + 1e-6)).T.astype(np.float32)


def fit_length(mel: np.ndarray, start: int = 0) -> np.ndarray:
    """Lặp lại hoặc cắt để có đúng CLIP_FRAMES khung, bắt đầu từ khung `start`."""
    return np.take(mel, np.arange(start, start + CLIP_FRAMES) % mel.shape[1], axis=1)


def extract(signal: np.ndarray) -> np.ndarray:
    """Vector đặc trưng độ dài cố định cho SVM. `signal` là float mono ở tần số `RATE`."""
    full_length = len(signal)
    signal = prepare(signal)
    frames = np.lib.stride_tricks.sliding_window_view(signal, FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)) ** 2
    bins = np.fft.rfftfreq(FFT, 1 / RATE)

    mel = np.log(power @ _filters().T + 1e-8)
    mfcc = dct(mel, type=2, axis=1, norm="ortho")[:, :SETTINGS["mfcc"]]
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
              [min(1.0, len(signal) / full_length)]]
    return np.concatenate(parts)
