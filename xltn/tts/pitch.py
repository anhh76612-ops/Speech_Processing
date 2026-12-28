"""Cao độ (F0): đo từ tín hiệu bằng tự tương quan, và sinh đường nét cho sáu thanh điệu."""
from __future__ import annotations

import numpy as np

F0_MIN, F0_MAX = 70.0, 400.0
VOICING_THRESHOLD = 0.45

# (vị trí trong âm tiết 0..1, độ lệch theo nửa cung so với giọng nền)
TONES = {
    1: [(0, 0.5), (1, 0.0)],                                     # ngang: bằng phẳng
    2: [(0, -2.0), (1, -5.5)],                                   # huyền: đi xuống đều
    3: [(0, 0.0), (0.4, -1.5), (0.5, -4.0), (0.6, 1.0), (1, 6.0)],  # ngã: gãy giữa rồi vút lên
    4: [(0, -1.0), (0.55, -6.0), (1, -1.5)],                     # hỏi: xuống rồi lên
    5: [(0, 0.0), (0.4, 0.8), (1, 6.0)],                         # sắc: đi lên
    6: [(0, -2.0), (0.5, -3.5), (1, -8.0)],                      # nặng: xuống nhanh, tắc lại
}


def tone_contour(tone: int, base: float, count: int) -> np.ndarray:
    """F0 (Hz) cho `count` khung của một âm tiết."""
    times, semitones = zip(*TONES[tone])
    return base * 2 ** (np.interp(np.linspace(0, 1, count), times, semitones) / 12)


def estimate(frame: np.ndarray, rate: int) -> tuple[float, float]:
    """Trả về (F0 theo Hz, độ tuần hoàn 0..1) của một khung bằng tự tương quan chuẩn hoá.

    F0 bằng 0 khi khung vô thanh.
    """
    frame = frame - frame.mean()
    if np.sqrt(np.mean(frame**2)) < 1e-4:
        return 0.0, 0.0
    size = len(frame)
    spectrum = np.fft.rfft(frame, 2 * size)
    correlation = np.fft.irfft(np.abs(spectrum) ** 2)[:size]
    low, high = int(rate / F0_MAX), min(int(rate / F0_MIN), size - 2)
    # Năng lượng của hai đoạn chồng nhau ở từng độ trễ, để đỉnh không bị giảm khi trễ lớn.
    energy = np.concatenate([[0], np.cumsum(frame**2)])
    lags = np.arange(size)
    norm = np.sqrt(energy[size - lags] * (energy[size] - energy[lags])) + 1e-12
    score = correlation / norm
    window = score[low:high + 1]
    best = window.max()
    if best < VOICING_THRESHOLD:
        return 0.0, max(best, 0.0)
    # Lấy đỉnh sớm nhất gần bằng đỉnh cao nhất để tránh nhầm sang bội của chu kỳ.
    peaks = np.flatnonzero(
        (window >= 0.9 * best)
        & (window >= np.append(window[1:], -1)) & (window >= np.insert(window[:-1], 0, -1)))
    lag = int(peaks[0] if len(peaks) else window.argmax()) + low
    left, middle, right = score[lag - 1], score[lag], score[lag + 1]
    curve = left - 2 * middle + right
    shift = 0.5 * (left - right) / curve if curve < 0 else 0.0
    return rate / (lag + float(np.clip(shift, -0.5, 0.5))), float(min(best, 1.0))
