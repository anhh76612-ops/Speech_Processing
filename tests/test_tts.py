import numpy as np
import pytest
from scipy.signal import lfilter

from xltn import pitch
from xltn.tts import lpc, lsf
from xltn.tts.synthesize import synthesize
from xltn.tts.vocoder import convert


def test_levinson_recovers_known_filter():
    true = np.array([1.0, -1.3, 0.8])
    signal = lfilter([1], true, np.random.default_rng(0).standard_normal(50_000))
    size = len(signal)
    correlation = np.array([signal[: size - k] @ signal[k:] / size for k in range(3)])
    coefficients, error = lpc.levinson_durbin(correlation, 2)
    np.testing.assert_allclose(coefficients, true, atol=0.02)
    assert error == pytest.approx(1.0, rel=0.05)


def track(signal):
    f0, periodicity = pitch.track(signal, lpc.RATE, lpc.HOP, len(signal) // lpc.HOP)
    return f0[10:-10], periodicity[10:-10]


@pytest.mark.parametrize("f0", [90, 150, 233, 350])
def test_pitch_of_harmonic_signal(f0):
    time = np.arange(lpc.RATE // 2) / lpc.RATE
    found, periodicity = track(sum(np.sin(2 * np.pi * f0 * k * time) / k for k in range(1, 6)))
    np.testing.assert_allclose(found, f0, rtol=0.03)
    assert periodicity.min() > 0.9


def test_noise_is_unvoiced():
    _, periodicity = track(np.random.default_rng(0).standard_normal(lpc.RATE // 2))
    assert np.mean(periodicity < lpc.VOICING_THRESHOLD) > 0.95


def test_lsf_round_trip_and_stability():
    noise = np.random.default_rng(0).standard_normal((20, 400)) * np.hamming(400)
    filters = np.array([lpc.analyze_frame(lfilter([1], [1, -0.9], x))[0] for x in noise])
    lines = lsf.from_lpc(filters)
    np.testing.assert_allclose(lsf.to_lpc(lines), filters, atol=1e-6)
    broken = np.random.default_rng(1).uniform(0, np.pi, lines.shape)
    for polynomial in lsf.to_lpc(lsf.stabilize(broken)):
        assert np.abs(np.roots(polynomial)).max() < 1


def voiced_f0(signal):
    f0 = lpc.analyze(signal).f0
    return f0[f0 > 0]


def test_tones_are_learned():
    """Thanh sắc phải kết thúc cao hơn thanh huyền, ở cùng một vị trí trong câu."""
    def ending(word):
        return np.median(voiced_f0(synthesize(f"đây là chữ {word}"))[-15:])
    assert ending("má") > 1.15 * ending("mà")


def test_vocoder_changes_pitch_and_length():
    source = synthesize("ma ma ma")
    output = convert(source, pitch=1.3, speed=0.5)
    assert np.median(voiced_f0(output)) == pytest.approx(1.3 * np.median(voiced_f0(source)), rel=0.05)
    assert len(output) == pytest.approx(2 * len(source), rel=0.02)


def test_speed_and_pitch_of_trained_voice():
    normal, fast = synthesize("xin chào các bạn"), synthesize("xin chào các bạn", 2, 0.7)
    assert len(fast) == pytest.approx(len(normal) / 2, rel=0.15)
    assert np.median(voiced_f0(fast)) == pytest.approx(0.7 * np.median(voiced_f0(normal)), rel=0.1)


def test_no_clicks_between_fricative_and_vowel():
    signal = synthesize("xử sáu tám")
    assert np.abs(signal).max() < 12 * np.sqrt(np.mean(signal**2))


@pytest.mark.parametrize("text", ["", "...", "   ", "ma " * 1000])
def test_unspeakable_text_is_rejected(text):
    with pytest.raises(ValueError):
        synthesize(text)
