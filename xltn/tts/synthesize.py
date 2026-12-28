"""Đọc văn bản tiếng Việt bằng giọng tự huấn luyện, dựng từ pitch + LPC.

    python -m xltn.tts.synthesize "Bạn nhận được 1.500.000đ" -o doc.wav --pitch 0.9
"""
from __future__ import annotations

import argparse
from itertools import groupby

import numpy as np

from .. import audio
from ..config import CONFIG
from ..vietnamese import PAUSE, normalize
from . import lpc
from .voice import speak

SETTINGS = CONFIG["tts"]


def clauses(text: str) -> list[list[str]]:
    """Chia câu ở dấu câu, mỗi phần là một hơi đọc."""
    words = normalize(text)
    parts = [list(group) for pause, group in groupby(words, PAUSE.__eq__) if not pause]
    if not parts:
        raise ValueError("Văn bản không có âm tiết nào đọc được")
    if sum(map(len, parts)) > SETTINGS["max_syllables"]:
        raise ValueError(f"Văn bản dài hơn {SETTINGS['max_syllables']} âm tiết")
    return parts


def synthesize(text: str, speed: float = 1.0, pitch: float = 1.0) -> np.ndarray:
    """Tín hiệu float mono ở tần số `lpc.RATE`."""
    pause = np.zeros(round(SETTINGS["pause_seconds"] / speed * lpc.RATE))
    pieces = []
    for words in clauses(text):
        pieces += [lpc.synthesize(speak(words, speed, pitch)), pause]
    output = np.concatenate(pieces[:-1])
    return 0.8 * output / (np.abs(output).max() + 1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text")
    parser.add_argument("-o", "--output", default="tts.wav")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch", type=float, default=1.0, help="hệ số nhân cao độ")
    args = parser.parse_args()
    audio.save(args.output, synthesize(args.text, args.speed, args.pitch), lpc.RATE)
    print(f"Đã ghi {args.output}")
