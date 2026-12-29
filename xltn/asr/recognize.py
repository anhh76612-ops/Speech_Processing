"""Nhận dạng tiếng Việt bằng HMM tự huấn luyện, giải mã bằng PocketSphinx.

    python -m xltn.asr.recognize ghi_am.wav             # câu tự do
    python -m xltn.asr.recognize ghi_am.wav --commands  # chỉ các lệnh trong config.toml
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from pocketsphinx import Decoder

from .. import audio
from ..config import CONFIG, MODELS
from .features import PAD_SECONDS, RATE, extract
from .lexicon import pronounce

MODEL = MODELS / "asr"


def jsgf(phrases: Iterable[str]) -> str:
    return ("#JSGF V1.0 UTF-8;\ngrammar commands;\npublic <command> = "
            + " | ".join(phrases) + ";\n")


class Recognizer:
    """Một mô hình âm học, hai cách tìm kiếm: mô hình ngôn ngữ (câu tự do) và văn phạm (lệnh)."""

    def __init__(self, model: Path = MODEL, phrases: Iterable[str] | None = None, **overrides):
        self.phrases = list(phrases or CONFIG["asr"]["commands"]["phrases"])
        # Tham số giải mã do `xltn.asr.evaluate --tune` dò trên tập dev.
        self.settings = json.loads((model / "decoder.json").read_text()) | overrides
        options = {k: v for k, v in self.settings.items() if k != "min_agreement"}
        self._decoder = Decoder(hmm=str(model / "hmm"), dict=str(model / "vi.dic"),
                                lm=str(model / "vi.lm.bin"), loglevel="FATAL", **options)
        self._free = self._decoder.current_search()
        words = {word for phrase in self.phrases for word in phrase.split()}
        for word in sorted(words):
            if self._decoder.lookup_word(word) is None:
                self._decoder.add_word(word, " ".join(pronounce(word)), True)
        # Tìm lại trên lưới từ (bestpath) làm mất từ cuối khi giải mã theo văn phạm.
        self._decoder.config["bestpath"] = False
        self._decoder.add_jsgf_string("commands", jsgf(self.phrases))

    def _decode(self, features: np.ndarray, search: str) -> str:
        self._decoder.activate_search(search)
        self._decoder.start_utt()
        self._decoder.process_cep(features.tobytes(), full_utt=True)
        self._decoder.end_utt()
        hypothesis = self._decoder.hyp()
        return hypothesis.hypstr if hypothesis else ""

    def transcribe(self, signal: np.ndarray) -> str:
        """Câu nói tự do. `signal` là float mono ở tần số `RATE`."""
        if len(signal) < RATE // 10:
            return ""
        return self._decode(extract(audio.denoise(signal, RATE), PAD_SECONDS), self._free)

    def command(self, signal: np.ndarray) -> str:
        """Lệnh khớp nhất, hoặc rỗng nếu câu tự do nghe được khác hẳn lệnh đó."""
        if len(signal) < RATE // 10:
            return ""
        features = extract(audio.denoise(signal, RATE), PAD_SECONDS)
        best = self._decode(features, "commands")
        if best not in self.phrases:
            return ""
        heard = self._decode(features, self._free)
        return best if agreement(best, heard) >= self.settings["min_agreement"] else ""


def agreement(reference: str, heard: str) -> float:
    """Độ giống nhau 0..1 theo âm vị."""
    expected = [p for word in reference.split() for p in pronounce(word)]
    actual = [p for word in heard.split() for p in pronounce(word)]
    return max(0.0, 1 - word_errors(expected, actual) / len(expected))


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    """Khoảng cách Levenshtein (thay + xoá + chèn)."""
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, actual in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1,
                                           previous + (expected != actual))
    return row[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--commands", action="store_true")
    args = parser.parse_args()
    samples = audio.load(args.wav, RATE)
    recognizer = Recognizer()
    text = recognizer.command(samples) if args.commands else recognizer.transcribe(samples)
    print(text or "(không nhận ra)")
