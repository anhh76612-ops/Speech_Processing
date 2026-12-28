import numpy as np
import pytest
from scipy.signal import lfilter

from xltn import audio
from xltn.tts import lpc, pitch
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


@pytest.mark.parametrize("f0", [90, 150, 233, 350])
def test_pitch_of_harmonic_signal(f0):
    time = np.arange(lpc.PITCH_WINDOW) / lpc.RATE
    frame = sum(np.sin(2 * np.pi * f0 * k * time) / k for k in range(1, 6))
    assert pitch.estimate(frame, lpc.RATE)[0] == pytest.approx(f0, rel=0.01)


def test_noise_is_unvoiced():
    noise = np.random.default_rng(0).standard_normal(lpc.PITCH_WINDOW)
    assert pitch.estimate(noise, lpc.RATE)[0] == 0


def voiced_f0(signal):
    f0 = lpc.analyze(signal).f0
    return f0[f0 > 0]


@pytest.mark.parametrize("word, rises", [("má", True), ("mà", False), ("mạ", False)])
def test_tone_is_audible_in_output(word, rises):
    f0 = voiced_f0(synthesize(word))
    start, end = np.median(f0[:10]), np.median(f0[-10:])
    assert (end > 1.15 * start) if rises else (end < 0.9 * start)


def test_vocoder_changes_pitch_and_length():
    source = synthesize("ma ma ma")
    output = convert(source, pitch=1.5, speed=0.5)
    assert np.median(voiced_f0(output)) == pytest.approx(1.5 * np.median(voiced_f0(source)), rel=0.05)
    assert len(output) == pytest.approx(2 * len(source), rel=0.02)


def test_no_clicks_between_fricative_and_vowel():
    signal = synthesize("xử sáu tám")
    assert np.abs(signal).max() < 12 * np.sqrt(np.mean(signal**2))


def test_recorded_voice_gets_requested_tone(tmp_path):
    audio.save(tmp_path / "ma.wav", synthesize("ma", base=150), lpc.RATE)
    f0 = voiced_f0(synthesize("má", base=150, voice=tmp_path))
    assert np.median(f0[-10:]) > 1.15 * np.median(f0[:10])


@pytest.mark.parametrize("text", ["", "...", "   "])
def test_empty_text_is_rejected(text):
    with pytest.raises(ValueError):
        synthesize(text)
