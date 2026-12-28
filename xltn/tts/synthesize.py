"""Đọc văn bản tiếng Việt thành tiếng nói bằng cao độ và hệ số LPC.

    python -m xltn.tts.synthesize "Xin chào các bạn" -o xin_chao.wav

Hai nguồn hệ số LPC:
- Mặc định: tính từ formant theo quy tắc, đọc được mọi âm tiết tiếng Việt.
- `--voice thu_muc`: trích từ giọng thật. Mỗi tệp là một âm tiết không dấu thanh,
  ví dụ `chao.wav` dùng cho chào, cháo, chảo, vì thanh điệu do cao độ quyết định.
  Âm tiết chưa thu thì dùng quy tắc.
"""
from __future__ import annotations

import argparse
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import audio
from ..vietnamese import PAUSE, normalize, parse, split_tone
from . import lpc, phonemes, pitch

SYLLABLE_SECONDS = 0.30
PAUSE_SECONDS = 0.28
GAP_SECONDS = 0.02
MAX_SYLLABLES = 300
STOPS = ("P", "T", "K")
BREATH = np.array([1.0, 1.0, 0.95, 0.8, 0.6])  # tần số càng cao càng nhiều hơi
VOICES = {"nam": 120.0, "nu": 210.0}  # cao độ nền (Hz)


def synthesize(text: str, base: float = VOICES["nam"], speed: float = 1.0,
               voice: Path | None = None) -> np.ndarray:
    """Trả về tín hiệu 16 kHz."""
    if not 0.4 <= speed <= 2.5:
        raise ValueError("Tốc độ phải trong khoảng 0.4 đến 2.5")
    tokens = normalize(text)
    if not any(t != PAUSE for t in tokens):
        raise ValueError("Văn bản không có âm tiết nào đọc được")
    if len(tokens) > MAX_SYLLABLES:
        raise ValueError(f"Văn bản quá dài (tối đa {MAX_SYLLABLES} âm tiết)")

    parts: list[lpc.Frames] = [_silence(0.05)]
    phrase_start = 0
    for index, token in enumerate(tokens):
        if token == PAUSE:
            parts.append(_silence(PAUSE_SECONDS / speed))
            phrase_start = index + 1
            continue
        last = index + 1 == len(tokens) or tokens[index + 1] == PAUSE
        # Ngữ điệu câu: giọng thấp dần, âm tiết cuối kéo dài.
        drift = 2 ** (-min(index - phrase_start, 12) * 0.2 / 12)
        seconds = SYLLABLE_SECONDS * (1.3 if last else 1.0) / speed
        recording = _recorded_unit(voice, token) if voice else None
        if recording is not None:
            parts.append(_from_recording(recording, token, base * drift, seconds))
        else:
            parts.append(_from_rules(token, base * drift, seconds))
        parts.append(_silence(GAP_SECONDS / speed))
    parts.append(_silence(0.05))
    frames = lpc.Frames(*(np.concatenate([getattr(p, f) for p in parts])
                          for f in ("f0", "voicing", "gain", "lpc")))
    output = lpc.synthesize(frames)
    return 0.8 * output / (np.abs(output).max() + 1e-9)


def _silence(seconds: float) -> lpc.Frames:
    count = max(1, round(seconds * lpc.RATE / lpc.HOP))
    flat = np.zeros((count, lpc.ORDER + 2))
    flat[:, 0] = 1
    return lpc.Frames(np.zeros(count), np.zeros((count, lpc.BANDS)), np.zeros(count), flat)


def _apply_tone(gain: np.ndarray, tone: int, stopped: bool) -> np.ndarray:
    """Thanh ngã và thanh nặng có tắc thanh môn, thể hiện bằng âm lượng."""
    position = np.linspace(0, 1, len(gain))
    if tone == 3:
        gain = gain * (1 - 0.85 * np.exp(-((position - 0.5) / 0.06) ** 2))
    elif tone == 6 and not stopped:  # có p, t, c ở cuối thì đã khép sẵn
        gain = gain * np.interp(position, [0, 0.55, 0.75, 1], [1, 1, 0.15, 0])
    return gain


def _from_rules(word: str, base: float, seconds: float) -> lpc.Frames:
    syllable = parse(word)
    points, voiced_from = phonemes.syllable_points(syllable, seconds)
    coefficients, level, voicing = phonemes.render_points(points)
    count = len(level)
    start = min(round(voiced_from * lpc.RATE / lpc.HOP), count - 2)
    f0 = np.full(count, pitch.tone_contour(syllable.tone, base, 2)[0])
    f0[start:] = pitch.tone_contour(syllable.tone, base, count - start)
    level[start:] = _apply_tone(
        level[start:], syllable.tone, syllable.final in STOPS)
    # Chuẩn hoá theo năng lượng đáp ứng tần số để `level` đúng là biên độ hiệu dụng ở đầu ra.
    padded = np.zeros((count, lpc.ORDER + 2))
    padded[:, :coefficients.shape[1]] = coefficients
    spectrum = np.fft.rfft(padded, 1024, axis=1)
    power = np.mean(1 / np.abs(spectrum) ** 2, axis=1)
    return lpc.Frames(f0, voicing[:, None] * BREATH, 0.2 * level / np.sqrt(power), padded)


def _from_recording(unit: lpc.Frames, word: str, base: float, seconds: float) -> lpc.Frames:
    """Giữ LPC của giọng thật, thay cao độ bằng đường nét của thanh điệu cần đọc."""
    frames = unit.stretch(max(2, round(seconds * lpc.RATE / lpc.HOP)))
    syllable = parse(word)
    tone = syllable.tone
    voiced = np.flatnonzero(frames.f0 > 0)
    if len(voiced) > 1:
        first, end = voiced[0], voiced[-1] + 1
        contour = pitch.tone_contour(tone, base, end - first)
        frames.f0[first:end] = np.where(frames.f0[first:end] > 0, contour, 0)
        frames.gain[first:end] = _apply_tone(
            frames.gain[first:end], tone, syllable.final in STOPS)
    return frames


def _recorded_unit(voice: Path, word: str) -> lpc.Frames | None:
    base = split_tone(word)[0]
    for name in (base, unicodedata.normalize("NFD", base)):
        path = Path(voice) / f"{name}.wav"
        if path.is_file():
            return _analyze_unit(path, path.stat().st_mtime_ns)
    return None


@lru_cache(maxsize=2000)
def _analyze_unit(path: Path, _modified: int) -> lpc.Frames:
    signal = audio.trim_silence(audio.load(path, lpc.RATE), lpc.RATE, margin=0.02)
    frames = lpc.analyze(signal * 0.2 / (np.sqrt(np.mean(signal**2)) + 1e-9))
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text")
    parser.add_argument("-o", "--output", default="tts.wav")
    parser.add_argument("--base", type=float, default=VOICES["nam"], help="cao độ nền (Hz)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--voice", type=Path, help="thư mục âm tiết đã thu")
    args = parser.parse_args()
    audio.save(args.output, synthesize(args.text, args.base, args.speed, args.voice), lpc.RATE)
    print(f"Đã ghi {args.output}")
