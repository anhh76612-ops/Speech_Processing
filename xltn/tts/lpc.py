"""Phân tích và tổng hợp LPC (mô hình nguồn - bộ lọc).

    s[n] = G * e[n] - a1*s[n-1] - ... - ap*s[n-p]

e[n] là chuỗi xung theo cao độ (hữu thanh) hoặc nhiễu trắng (vô thanh), phương sai bằng 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert, lfilter, medfilt, resample_poly

from . import pitch

RATE = 16000
HOP = 80           # 5 ms
WINDOW = 400       # 25 ms cho LPC
PITCH_WINDOW = 640  # 40 ms cho cao độ
ORDER = 18
TAIL = 2 * HOP
# Mỗi dải tần có độ hữu thanh riêng: tiếng thật có nhiều hơi ở tần số cao.
BAND_EDGES = (0, 1000, 2000, 4000, 6000, 8000)
BANDS = len(BAND_EDGES) - 1
OVERSAMPLE = 4
PRE_EMPHASIS = 0.97


@dataclass
class Frames:
    """Tham số của tiếng nói, mỗi hàng là một khung 5 ms."""
    f0: np.ndarray       # Hz, 0 nếu vô thanh
    voicing: np.ndarray  # mỗi hàng BANDS dải tần: 0 = toàn nhiễu, 1 = toàn xung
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
    lpc = np.zeros((count, order + 2))
    for i in range(count):
        center = PITCH_WINDOW + i * HOP + HOP // 2
        coefficients, gain[i] = analyze_frame(
            padded_emphasized[center - WINDOW // 2: center + WINDOW // 2] * window, order)
        lpc[i] = np.convolve(coefficients, [1, -PRE_EMPHASIS])
        f0[i], _ = pitch.estimate(
            padded[center - PITCH_WINDOW // 2: center + PITCH_WINDOW // 2], RATE)
    f0 = medfilt(f0, 5)
    return Frames(f0, band_voicing(signal, f0), gain, lpc)


def split_bands(signal: np.ndarray) -> np.ndarray:
    """Tách tín hiệu thành BANDS dải tần, cộng lại đúng bằng tín hiệu ban đầu."""
    size = len(signal)
    spectrum = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(size, 1 / RATE)
    # Bộ lọc thông thấp có sườn cos rộng 300 Hz ở mỗi ranh giới; dải là hiệu của hai bộ lọc.
    lows = [np.zeros_like(frequencies)]
    lows += [0.5 + 0.5 * np.cos(np.pi * np.clip((frequencies - edge) / 300 + 0.5, 0, 1))
             for edge in BAND_EDGES[1:-1]]
    lows.append(np.ones_like(frequencies))
    return np.fft.irfft(spectrum * np.diff(lows, axis=0), size, axis=1)


def band_voicing(signal: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Độ tuần hoàn của từng dải tần tại chu kỳ cao độ đã biết (như bộ mã hoá MELP)."""
    voicing = np.zeros((len(f0), BANDS))
    if not (f0 > 0).any():
        return voicing
    tracks = []
    for index, band in enumerate(split_bands(signal)):
        tracks.append([band] if index < 2 else [band, np.abs(hilbert(band))])
    half = PITCH_WINDOW // 2
    tracks = [[np.pad(x, PITCH_WINDOW) for x in group] for group in tracks]
    for i in np.flatnonzero(f0 > 0):
        center, lag = PITCH_WINDOW + i * HOP + HOP // 2, round(RATE / f0[i])
        for band, group in enumerate(tracks):
            for track in group:
                frame = track[center - half: center + half]
                frame = frame - frame.mean()
                a, b = frame[:-lag], frame[lag:]
                score = a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12)
                voicing[i, band] = max(voicing[i, band], score)
    return np.clip(voicing, 0, 1)


def _dispersed_pulse(size: int = 160) -> np.ndarray:
    """Xung có phổ biên độ phẳng nhưng pha trải ra khoảng 2 ms, nên bớt tiếng rè."""
    frequency = np.linspace(0, 1, size // 2 + 1)
    delay = 0.002 * RATE  # độ trễ nhóm tăng dần theo tần số
    phase = -2 * np.pi * (size // 4 * frequency / 2 + delay * frequency**2 / 4)
    phase[-1] = np.round(phase[-1] / np.pi) * np.pi
    return np.fft.irfft(np.exp(1j * phase), size)


PULSE = _dispersed_pulse()


def excitation(f0: np.ndarray, voicing: np.ndarray, seed: int = 0) -> np.ndarray:
    """Nguồn kích thích: trong mỗi dải tần, trộn xung theo cao độ với nhiễu trắng."""
    count = len(f0) * HOP
    voiced = f0 > 0
    noise = np.random.default_rng(seed).standard_normal(count)
    if not voiced.any():
        return noise
    # Cao độ biến thiên liên tục, và xung đặt trên lưới mịn gấp 4 lần:
    # làm tròn theo mẫu 16 kHz sẽ khiến chu kỳ rung và giọng bị rè.
    fine = count * OVERSAMPLE
    frame = (np.arange(fine) / OVERSAMPLE - HOP / 2) / HOP
    track = np.interp(frame, np.flatnonzero(voiced), f0[voiced])
    track *= np.repeat(voiced, HOP * OVERSAMPLE)
    phase = np.cumsum(track / (RATE * OVERSAMPLE))
    positions = np.flatnonzero(np.diff(np.floor(phase), prepend=0.0) > 0)
    train = np.zeros(fine)
    train[positions] = np.sqrt(RATE / track[positions]) * OVERSAMPLE
    pulses = resample_poly(train, 1, OVERSAMPLE)
    pulses = np.convolve(pulses, PULSE)[len(PULSE) // 4 // 2:][:count]

    time = (np.arange(count) - HOP / 2) / HOP
    output = np.zeros(count)
    for band, (pulse_band, noise_band) in enumerate(zip(split_bands(pulses), split_bands(noise))):
        mix = np.clip(np.interp(time, np.arange(len(f0)), voicing[:, band]), 0, 1)
        output += np.sqrt(mix) * pulse_band + np.sqrt(1 - mix) * noise_band
    return output


def synthesize(frames: Frames) -> np.ndarray:
    """Cho nguồn kích thích đi qua bộ lọc toàn cực 1/A(z) thay đổi theo từng khung."""
    source = excitation(frames.f0, frames.voicing)
    source *= np.repeat(frames.gain, HOP)  # G đi kèm A(z) của đúng khung đó, không nội suy
    order = frames.lpc.shape[1] - 1
    output = np.zeros(order + len(source))
    tails = np.zeros(len(source) + TAIL)
    voiced = frames.voicing[:, 0] >= 0.5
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
