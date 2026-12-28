"""Căn thời gian từng âm vị trong một câu đã biết nội dung, bằng HMM của phần nhận dạng."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from pocketsphinx import Decoder

from ..config import CONFIG
from .features import PAD_SECONDS, extract
from .lexicon import pronounce
from .recognize import MODEL

HOP_SECONDS = CONFIG["asr"]["hop_seconds"]


class Phone(NamedTuple):
    name: str     # tên âm vị, "SIL" là khoảng lặng
    word: int     # thứ tự của từ trong câu, -1 với khoảng lặng
    seconds: float


class Aligner:
    def __init__(self, hmm: Path = MODEL / "hmm"):
        self._decoder = Decoder(hmm=str(hmm), dict=str(MODEL / "vi.dic"), lm=None,
                                loglevel="FATAL", bestpath=False,  # bestpath làm mất từ cuối
                                beam=1e-80, pbeam=1e-80, wbeam=1e-60)

    def align(self, signal: np.ndarray, words: list[str]) -> list[Phone]:
        """Báo ValueError nếu âm thanh không khớp với câu."""
        for word in set(words):
            if self._decoder.lookup_word(word) is None:
                self._decoder.add_word(word, " ".join(pronounce(word)), True)
        data = extract(signal, PAD_SECONDS, trim=False).tobytes()
        self._decoder.set_align_text(" ".join(words))
        try:
            self._pass(data)
            self._decoder.set_alignment()  # lượt hai căn đến từng âm vị
            self._pass(data)
        except RuntimeError as error:
            raise ValueError("Không căn được câu này") from error
        alignment = self._decoder.get_alignment()
        if alignment is None:
            raise ValueError("Không căn được câu này")
        phones, position = [], -1
        for word in alignment.words():
            spoken = not word.name.startswith("<")
            position += spoken
            for phone in word:
                phones.append(Phone(phone.name, position if spoken else -1,
                                    phone.duration * HOP_SECONDS))
        if position + 1 != len(words):
            raise ValueError("Không căn được câu này")
        return _remove_padding(phones)

    def _pass(self, data: bytes) -> None:
        self._decoder.start_utt()
        self._decoder.process_cep(data, full_utt=True)
        self._decoder.end_utt()


def _remove_padding(phones: list[Phone]) -> list[Phone]:
    """Trừ phần đệm đã thêm ở hai đầu; đệm luôn nằm trong khoảng lặng đầu và cuối câu."""
    for order in (1, -1):
        phones = phones[::order]
        left = PAD_SECONDS
        while left > 1e-6 and phones:
            cut = min(left, phones[0].seconds)
            left -= cut
            phones[0] = phones[0]._replace(seconds=phones[0].seconds - cut)
            if phones[0].seconds < 1e-6 and phones[0].name == "SIL":
                phones = phones[1:]
            elif left > 1e-6:
                phones[0] = phones[0]._replace(seconds=0.0)
                break
        phones = phones[::order]
    return phones
