"""Nhận dạng lệnh tiếng Việt bằng PocketSphinx với mô hình HMM tự huấn luyện.

    python -m xltn.asr.recognize ghi_am.wav
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pocketsphinx import Decoder

from .. import audio
from .commands import COMMANDS, RATE

MODEL = Path(__file__).resolve().parents[2] / "models" / "asr"
MIN_WORD_MATCH = 0.5


@dataclass(frozen=True)
class Result:
    command: str     # lệnh khớp nhất theo văn phạm 15 lệnh
    free_text: str   # chuỗi từ khi cho phép ghép từ tuỳ ý
    accepted: bool   # hai kết quả trên có đủ giống nhau để tin không

    @property
    def text(self) -> str:
        return self.command if self.accepted else ""


class Recognizer:
    """Giải mã Viterbi hai lần: một lần theo văn phạm lệnh, một lần ghép từ tự do.

    Văn phạm lệnh luôn trả về một lệnh nào đó, kể cả khi đầu vào không phải tiếng nói.
    So với kết quả ghép từ tự do cho biết có nên tin kết quả đó hay không.
    """

    def __init__(self, model: Path = MODEL):
        self._decoder = Decoder(
            hmm=str(model / "hmm"), dict=str(model / "vi.dic"),
            samprate=RATE, lm=None, loglevel="FATAL",
            beam=1e-100, pbeam=1e-100,  # chọn trên tập dev
        )
        words = sorted({word for text in COMMANDS.values() for word in text.split()})
        self._decoder.add_jsgf_file("commands", str(model / "vi.gram"))
        self._decoder.add_jsgf_string(
            "words",
            "#JSGF V1.0 UTF-8;\ngrammar words;\npublic <words> = (" + " | ".join(words) + ")+;\n")

    def _decode(self, pcm: bytes, search: str) -> str:
        self._decoder.activate_search(search)
        self._decoder.start_utt()
        self._decoder.process_raw(pcm, full_utt=True)
        self._decoder.end_utt()
        hypothesis = self._decoder.hyp()
        return hypothesis.hypstr if hypothesis else ""

    def recognize(self, signal: np.ndarray) -> Result:
        """`signal` là float mono ở tần số `RATE`."""
        if len(signal) < RATE // 10:
            return Result("", "", False)
        pcm = audio.to_pcm16(audio.dither(audio.trim_silence(signal, RATE)))
        command = complete(self._decode(pcm, "commands"))
        free = self._decode(pcm, "words")
        words = command.split()
        matched = len(words) - word_errors(words, free.split())
        accepted = bool(words) and matched / len(words) >= MIN_WORD_MATCH
        return Result(command, free, accepted)


def complete(text: str) -> str:
    """Bộ giải mã đôi khi dừng trước từ cuối ("tắt ti"). Điền nốt nếu chỉ có một lệnh khớp."""
    matches = [command for command in COMMANDS.values() if (command + " ").startswith(text + " ")]
    return matches[0] if text and len(matches) == 1 else ""


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    """Khoảng cách Levenshtein theo từ (thay + xoá + chèn)."""
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, actual in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1,
                                           previous + (expected != actual))
    return row[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    result = Recognizer().recognize(audio.load(parser.parse_args().wav, RATE))
    print(result.text or "(không nhận ra lệnh nào)")
    sys.exit(not result.accepted)
