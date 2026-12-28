"""Đặc trưng cho HMM: MFCC tự tính, cộng log F0 và độ hữu thanh để phân biệt thanh điệu."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import dct

from .. import audio, pitch
from ..config import CONFIG

SETTINGS = CONFIG["asr"]
RATE = SETTINGS["rate"]
HOP = round(SETTINGS["hop_seconds"] * RATE)
WINDOW = round(SETTINGS["window_seconds"] * RATE)
FFT = int(2 ** np.ceil(np.log2(WINDOW)))
SIZE = SETTINGS["cepstra"] + (2 if SETTINGS["use_pitch"] else 0)
PRE_EMPHASIS = 0.97
PAD_SECONDS = SETTINGS["decode_pad_seconds"]


@lru_cache(maxsize=64)
def _filters(warp: float) -> np.ndarray:
    return audio.mel_filters(RATE, FFT, SETTINGS["mel_filters"], SETTINGS["mel_low_hz"] * warp,
                             min(SETTINGS["mel_high_hz"] * warp, RATE / 2))


def extract(signal: np.ndarray, pad_seconds: float = 0.0, trim: bool = True,
            warp: float = 1.0) -> np.ndarray:
    """Ma trận (số khung, SIZE) kiểu float32. Trừ trung bình và delta do Sphinx làm.

    `warp` co giãn trục tần số như thể người nói có khoang miệng dài hoặc ngắn hơn.
    """
    if trim:
        signal = audio.trim_silence(signal, RATE, SETTINGS["trim_margin_seconds"])
    if pad_seconds:
        signal = audio.pad_with_noise(signal, RATE, pad_seconds)
    if len(signal) < WINDOW + HOP:
        signal = np.pad(signal, (0, WINDOW + HOP - len(signal)))
    signal = signal / (np.abs(signal).max() + 1e-9)
    emphasized = np.append(signal[0], signal[1:] - PRE_EMPHASIS * signal[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, WINDOW)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hamming(WINDOW), FFT, axis=1)) ** 2
    # log1p giữ mọi giá trị không âm: Sphinx coi khung có C0 < 0 là im lặng tuyệt đối và bỏ qua.
    mel = np.log1p(power @ _filters(warp).T * 1e7)
    cepstra = dct(mel, type=2, axis=1, norm="ortho")[:, :SETTINGS["cepstra"]]
    order = np.arange(SETTINGS["cepstra"])
    cepstra *= 1 + SETTINGS["lifter"] / 2 * np.sin(np.pi * order / SETTINGS["lifter"])
    if SETTINGS["use_pitch"]:
        f0, voicing = pitch.track(signal, RATE, HOP, len(cepstra))
        cepstra = np.column_stack([cepstra, 12 * np.log2(f0), 10 * voicing])
    return cepstra.astype(np.float32)


def write_mfc(path, features: np.ndarray) -> None:
    """Định dạng tệp đặc trưng của Sphinx: số phần tử (int32) rồi tới các số float32."""
    with open(path, "wb") as handle:
        handle.write(np.array([features.size], dtype="<i4").tobytes())
        handle.write(features.astype("<f4").tobytes())
