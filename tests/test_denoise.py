"""Kiểm tra bộ lọc ù trầm và khử nhiễu nền thích ứng trong xltn.audio."""
import numpy as np

from xltn import audio


def test_denoise_removes_low_frequency_hum():
    rate = 16000
    t = np.arange(rate) / rate
    hum = 0.5 * np.sin(2 * np.pi * 40 * t)
    voice = 0.3 * np.sin(2 * np.pi * 400 * t)
    cleaned = audio.denoise(hum + voice, rate)
    assert len(cleaned) == len(hum)
    # Ù 40 Hz bị suy giảm mạnh, thành phần 400 Hz gần như giữ nguyên.
    fft_freqs = np.fft.rfftfreq(rate, 1 / rate)
    before = np.abs(np.fft.rfft(hum + voice))
    after = np.abs(np.fft.rfft(cleaned))
    assert after[np.argmin(np.abs(fft_freqs - 40))] < 0.1 * before[np.argmin(np.abs(fft_freqs - 40))]
    assert after[np.argmin(np.abs(fft_freqs - 400))] > 0.9 * before[np.argmin(np.abs(fft_freqs - 400))]


def test_denoise_reduces_stationary_background_noise():
    rate = 16000
    rng = np.random.default_rng(42)
    t = np.arange(2 * rate) / rate
    signal = np.zeros_like(t)
    # Đoạn giữa có tín hiệu giọng, hai đầu chỉ có nhiễu nền.
    signal[rate // 2: 3 * rate // 2] = 0.4 * np.sin(2 * np.pi * 300 * t[rate // 2: 3 * rate // 2])
    noisy = signal + 0.08 * rng.standard_normal(len(t))

    cleaned = audio.denoise(noisy, rate)
    before_noise_rms = np.sqrt(np.mean(noisy[:rate // 3] ** 2))
    after_noise_rms = np.sqrt(np.mean(cleaned[:rate // 3] ** 2))
    assert after_noise_rms < 0.45 * before_noise_rms


def test_denoise_respects_disabled_flag(monkeypatch):
    signal = np.random.default_rng(0).standard_normal(16000)
    monkeypatch.setitem(audio.CONFIG, "denoise", {"enabled": False})
    assert np.array_equal(audio.denoise(signal, 16000), signal)


def test_denoise_preserves_dtype_and_length():
    signal = (0.2 * np.random.default_rng(1).standard_normal(16000)).astype(np.float32)
    cleaned = audio.denoise(signal, 16000)
    assert cleaned.dtype == np.float32
    assert len(cleaned) == len(signal)
