"""Phân tích và tổng hợp LPC (mô hình nguồn - bộ lọc).

    s[n] = G * e[n] - a1*s[n-1] - ... - ap*s[n-p]

e[n] là chuỗi xung theo cao độ (hữu thanh) hoặc nhiễu trắng (vô thanh), phương sai bằng 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, medfilt

from . import pitch

RATE = 16000
HOP = 80           # 5 ms
WINDOW = 400       # 25 ms cho LPC
PITCH_WINDOW = 640  # 40 ms cho cao độ
ORDER = 18
TAIL = 2 * HOP
PRE_EMPHASIS = 0.97


@dataclass
class Frames:
    """Tham số của tiếng nói, mỗi hàng là một khung 5 ms."""
    f0: np.ndarray       # Hz, 0 nếu vô thanh
    voicing: np.ndarray  # 0 = toàn nhiễu, 1 = toàn xung
    gain: np.ndarray     # G
    lpc: np.ndarray      # [1, a1, ..., ap], đã gồm cực giải nhấn nếu có tiền nhấn

    def __len__(self) -> int:
        return len(self.f0)

    def stretch(self, count: int) -> "Frames":
        """Kéo hoặc nén thời gian về `count` khung mà không đổi cao độ."""
        index = np.linspace(0, len(self) - 1, count).round().astype(int)
        return Frames(self.f0[index], self.voicing[index], self.gain[index], self.lpc[index])


def levinson_durbin(autocorrelation: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    """Giải hệ Yule-Walker. Trả về ([1, a1..ap], năng lượng sai số dự đoán)."""
    coefficients = np.zeros(order + 1)
    coefficients[0] = 1.0
    error = float(autocorrelation[0])
    if error <= 0:
        return coefficients, 0.0
    for i in range(1, order + 1):
        reflection = -coefficients[:i] @ autocorrelation[i:0:-1] / error
        coefficients[1:i + 1] += reflection * coefficients[i - 1::-1][:i]
        error *= 1 - reflection**2
    return coefficients, error


def analyze_frame(frame: np.ndarray, order: int = ORDER) -> tuple[np.ndarray, float]:
    """LPC của một khung đã nhân cửa sổ. Trả về (hệ số, G)."""
    size = len(frame)
    correlation = np.correlate(frame, frame, "full")[size - 1:size + order]
    correlation = correlation / size
    correlation[0] = correlation[0] * 1.0001 + 1e-12  # giữ ma trận xác định dương
    coefficients, error = levinson_durbin(correlation, order)
    return coefficients, float(np.sqrt(error))


def analyze(signal: np.ndarray, order: int = ORDER) -> Frames:
    """Tách tín hiệu 16 kHz thành cao độ, độ lợi và hệ số LPC."""
    count = max(1, len(signal) // HOP)
    emphasized = lfilter([1, -PRE_EMPHASIS], [1], signal)
    padded = np.pad(signal, PITCH_WINDOW)
    padded_emphasized = np.pad(emphasized, PITCH_WINDOW)
    window = np.hamming(WINDOW)
    window /= np.sqrt(np.mean(window**2))
    f0, gain = np.zeros(count), np.zeros(count)
    voicing = np.zeros(count)
    lpc = np.zeros((count, order + 2))
    for i in range(count):
        center = PITCH_WINDOW + i * HOP + HOP // 2
        coefficients, gain[i] = analyze_frame(
            padded_emphasized[center - WINDOW // 2: center + WINDOW // 2] * window, order)
        lpc[i] = np.convolve(coefficients, [1, -PRE_EMPHASIS])
        f0[i], voicing[i] = pitch.estimate(
            padded[center - PITCH_WINDOW // 2: center + PITCH_WINDOW // 2], RATE)
    f0 = medfilt(f0, 5)
    voicing = np.where(f0 > 0, np.clip(voicing, 0, 1), 0)
    return Frames(f0, voicing, gain, lpc)


def excitation(f0: np.ndarray, voicing: np.ndarray, seed: int = 0) -> np.ndarray:
    """Nguồn kích thích: xung theo cao độ trộn với nhiễu, năng lượng trung bình bằng 1."""
    pitch_track = np.repeat(np.where(f0 > 0, f0, 0.0), HOP)
    phase = np.cumsum(pitch_track / RATE)
    pulses = np.diff(np.floor(phase), prepend=0.0) > 0
    source = np.zeros(len(phase))
    source[pulses] = np.sqrt(RATE / pitch_track[pulses])
    noise = np.random.default_rng(seed).standard_normal(len(phase))
    mix = np.repeat(voicing, HOP)
    return np.sqrt(mix) * source + np.sqrt(1 - mix) * noise


def synthesize(frames: Frames) -> np.ndarray:
    """Cho nguồn kích thích đi qua bộ lọc toàn cực 1/A(z) thay đổi theo từng khung."""
    source = excitation(frames.f0, frames.voicing)
    source *= np.repeat(frames.gain, HOP)  # G đi kèm A(z) của đúng khung đó, không nội suy
    order = frames.lpc.shape[1] - 1
    output = np.zeros(order + len(source))
    tails = np.zeros(len(source) + TAIL)
    voiced = frames.voicing >= 0.5
    for i, coefficients in enumerate(frames.lpc):
        start = order + i * HOP
        if i and voiced[i] != voiced[i - 1]:
            # Đổi giữa xát và hữu thanh: để bộ lọc cũ ngân nốt, bộ lọc mới bắt đầu từ 0.
            # Nếu truyền trạng thái sang, tạp âm tần số cao sẽ thành tiếng nổ.
            state = _state(frames.lpc[i - 1], output[start - order:start])
            tail, _ = lfilter([1.0], frames.lpc[i - 1], np.zeros(TAIL), zi=state)
            tails[i * HOP:i * HOP + TAIL] += tail
            state = np.zeros(order)
        else:
            state = _state(coefficients, output[start - order:start])
        output[start:start + HOP], _ = lfilter(
            [1.0], coefficients, source[i * HOP:(i + 1) * HOP], zi=state)
    return output[order:] + tails[:len(source)]


def _state(coefficients: np.ndarray, past: np.ndarray) -> np.ndarray:
    """Trạng thái bộ lọc toàn cực suy từ các mẫu ra gần nhất."""
    order = len(coefficients) - 1
    past = past[::-1]
    return np.array([-coefficients[k:] @ past[:order + 1 - k] for k in range(1, order + 1)])
