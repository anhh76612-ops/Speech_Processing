"""Nhận dạng câu nói tiếng Việt tự do bằng mạng nơ-ron Zipformer đã huấn luyện sẵn.

    python -m xltn.asr.speech ghi_am.wav

Mô hình này do người khác huấn luyện, dùng để đối chiếu với HMM của đồ án (`recognize.py`).
"""
from __future__ import annotations

import argparse
import re
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import sherpa_onnx

from .. import audio
from ..config import CONFIG
from ..pretrained import path_of

RATE = 16000


@lru_cache(maxsize=1)
def _model() -> sherpa_onnx.OfflineRecognizer:
    folder = path_of("asr")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
        num_threads=2)


def _decode(signal: np.ndarray) -> tuple[str, np.ndarray]:
    """(câu nghe được, thời điểm của từng mảnh từ tính bằng giây)."""
    if len(signal) < RATE // 5:
        return "", np.empty(0)
    # Câu ngắn nhận tốt hơn khi có khoảng lặng hai đầu.
    signal = np.pad(signal, RATE // 2)
    model = _model()
    stream = model.create_stream()
    stream.accept_waveform(RATE, signal.astype(np.float32))
    model.decode_stream(stream)
    text = re.sub(r"\s+", " ", stream.result.text).strip().lower()
    return text, np.array(stream.result.timestamps) - 0.5


def transcribe(signal: np.ndarray) -> str:
    """`signal` là float mono 16 kHz. Trả về chữ thường, không dấu câu."""
    return _decode(signal)[0]


class Heard(NamedTuple):
    words: int           # số từ khác nhau; tiếng động vật thường chỉ ra một từ lặp lại
    loud: np.ndarray     # từng khung 10 ms có tiếng động không
    spoken: np.ndarray   # khung đó có nằm sát một từ nghe được không

    @property
    def share(self) -> float:
        """Tỷ lệ thời gian có tiếng động mà tiếng động đó là lời nói, từ 0 đến 1."""
        return float((self.loud & self.spoken).sum() / max(1, self.loud.sum()))


def listen(signal: np.ndarray) -> Heard:
    text, times = _decode(signal)
    settings = CONFIG["speech_detector"]
    hop = RATE // 100
    frames = signal[:len(signal) // hop * hop].reshape(-1, hop)
    level = np.sqrt((frames ** 2).mean(axis=1))
    loud = level > level.max(initial=0) * 10 ** (-settings["quiet_db"] / 20)
    centers = (np.arange(len(frames)) + 0.5) / 100
    spoken = (np.abs(centers[:, None] - times) < settings["word_reach_seconds"]).any(axis=1)
    return Heard(len(set(re.findall(r"\w+", text))), loud, spoken)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    print(transcribe(audio.load(parser.parse_args().wav, RATE)) or "(không nghe ra câu nào)")
