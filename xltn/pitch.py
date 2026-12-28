"""Đo cao độ (F0) bằng tự tương quan chuẩn hoá và quy hoạch động."""
from __future__ import annotations

import numpy as np

from .config import CONFIG

SETTINGS = CONFIG["pitch"]


def track(signal: np.ndarray, rate: int, hop: int, count: int | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (F0 theo Hz, độ tuần hoàn 0..1), mỗi khung `hop` mẫu một giá trị.

    F0 luôn liên tục, kể cả ở đoạn vô thanh; dùng độ tuần hoàn để biết đoạn nào hữu thanh.
    """
    count = count or max(1, len(signal) // hop)
    size = round(SETTINGS["window_seconds"] * rate)
    longest = int(np.ceil(rate / SETTINGS["min_hz"])) + 2
    # Khung dài thêm `longest` mẫu, nên mọi độ trễ đều so trên cùng số mẫu.
    total = size + longest
    padded = np.pad(signal, (total // 2, total + hop * count))
    starts = np.arange(count) * hop + hop // 2
    frames = padded[starts[:, None] + np.arange(total)]
    frames = frames - frames.mean(axis=1, keepdims=True)

    fft = int(2 ** np.ceil(np.log2(total + size)))
    head = np.fft.rfft(frames[:, :size], fft, axis=1)
    cross = np.fft.irfft(np.conj(head) * np.fft.rfft(frames, fft, axis=1), fft, axis=1)
    cross = cross[:, :longest]
    power = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    energy = power[:, size:size + longest] - power[:, :longest]
    floor = 1e-8 * size
    score = cross / np.sqrt((energy[:, :1] + floor) * (energy + floor))

    pitches = np.geomspace(SETTINGS["min_hz"], SETTINGS["max_hz"], SETTINGS["candidates"])
    lags = rate / pitches
    whole = lags.astype(int)
    part = lags - whole
    table = (1 - part) * score[:, whole] + part * score[:, whole + 1]

    octaves = np.log2(pitches)
    gain = table + SETTINGS["octave_cost"] * (octaves - octaves[0])
    jump = SETTINGS["jump_cost"] * np.abs(octaves[:, None] - octaves[None])
    best = gain[0]
    back = np.zeros(table.shape, dtype=np.int32)
    rows = np.arange(len(pitches))
    for i in range(1, count):
        reach = best[None] - jump
        back[i] = reach.argmax(axis=1)
        best = reach[rows, back[i]] + gain[i]
    path = np.empty(count, dtype=int)
    path[-1] = best.argmax()
    for i in range(count - 1, 0, -1):
        path[i - 1] = back[i, path[i]]

    # Tinh chỉnh quanh đỉnh bằng parabol để không bị kẹt ở các mức rời rạc.
    index = np.arange(count)
    lag = np.clip(np.round(lags[path]).astype(int), 1, longest - 2)
    left, middle, right = score[index, lag - 1], score[index, lag], score[index, lag + 1]
    curve = left - 2 * middle + right
    shift = np.where(curve < -1e-9, 0.5 * (left - right) / np.where(curve < -1e-9, curve, 1), 0)
    f0 = rate / (lag + np.clip(shift, -1, 1))
    return f0, np.clip(table[index, path], 0, 1)
