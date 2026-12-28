"""Nhận dạng câu nói tiếng Việt tự do bằng mạng nơ-ron Zipformer đã huấn luyện sẵn.

    python -m xltn.asr.speech ghi_am.wav

Phần này bổ sung cho mô hình HMM tự huấn luyện (`recognize.py`), vốn chỉ hiểu 15 lệnh.
"""
from __future__ import annotations

import argparse
import re
from functools import lru_cache

import numpy as np
import sherpa_onnx

from .. import audio
from ..pretrained import path_of

RATE = 16000


@lru_cache(maxsize=1)
def _model() -> sherpa_onnx.OfflineRecognizer:
    folder = path_of("asr")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
        num_threads=2)


def transcribe(signal: np.ndarray) -> str:
    """`signal` là float mono 16 kHz. Trả về chữ thường, không dấu câu."""
    if len(signal) < RATE // 5:
        return ""
    # Câu ngắn nhận tốt hơn khi có khoảng lặng hai đầu.
    signal = np.pad(signal, RATE // 2)
    model = _model()
    stream = model.create_stream()
    stream.accept_waveform(RATE, signal.astype(np.float32))
    model.decode_stream(stream)
    return re.sub(r"\s+", " ", stream.result.text).strip().lower()


def sounds_like_speech(signal: np.ndarray) -> bool:
    """Có ít nhất 3 từ khác nhau. Tiếng động vật thường chỉ ra một từ lặp lại."""
    return len(set(transcribe(signal).split())) >= 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    print(transcribe(audio.load(parser.parse_args().wav, RATE)) or "(không nghe ra câu nào)")
