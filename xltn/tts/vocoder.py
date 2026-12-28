"""Phân tích một bản ghi âm thành cao độ + LPC rồi dựng lại, có thể đổi giọng và tốc độ.

    python -m xltn.tts.vocoder vao.wav ra.wav --pitch 1.3 --speed 0.9
"""
from __future__ import annotations

import argparse

import numpy as np

from .. import audio
from . import lpc


def convert(signal: np.ndarray, pitch: float = 1.0, speed: float = 1.0) -> np.ndarray:
    if pitch <= 0 or speed <= 0:
        raise ValueError("pitch và speed phải lớn hơn 0")
    frames = lpc.analyze(signal)
    frames = frames.stretch(max(1, round(len(frames) / speed)))
    frames.f0 = frames.f0 * pitch
    output = lpc.synthesize(frames)
    peak = np.abs(output).max()
    return output * min(1.0, 0.95 / peak) if peak else output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--pitch", type=float, default=1.0, help="hệ số nhân cao độ")
    parser.add_argument("--speed", type=float, default=1.0, help="hệ số nhân tốc độ")
    args = parser.parse_args()
    source = audio.load(args.input, lpc.RATE)
    audio.save(args.output, convert(source, args.pitch, args.speed), lpc.RATE)
