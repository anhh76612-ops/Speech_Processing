"""Giọng đọc tự nhiên: mạng nơ-ron cho ngữ điệu, pitch + LPC tạo ra âm thanh.

    python -m xltn.tts.natural "Xin chào các bạn" -o xin_chao.wav

Mạng VITS (Piper, giọng VAIS-1000) đọc câu mẫu. Câu mẫu chỉ dùng để đo F0, độ hữu thanh,
độ lợi và hệ số LPC của từng khung 5 ms; âm thanh trả về được dựng lại hoàn toàn từ các
tham số đó bằng `lpc.synthesize`.
"""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import sherpa_onnx

from .. import audio
from ..pretrained import path_of
from ..runtime import create_sherpa
from ..vietnamese import expand_numbers
from . import lpc
from .vocoder import convert


@lru_cache(maxsize=1)
def _model() -> sherpa_onnx.OfflineTts:
    folder = path_of("tts")
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(folder / "vi_VN-vais1000-medium.onnx"), tokens=str(folder / "tokens.txt"),
        data_dir=str(folder / "espeak-ng-data"))
    return create_sherpa(lambda provider, threads: sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=vits, num_threads=threads, provider=provider))))


def reference(text: str, speed: float = 1.0) -> np.ndarray:
    """Câu mẫu 16 kHz do mạng nơ-ron đọc."""
    if not any(char.isalnum() for char in text):
        raise ValueError("Văn bản không có âm tiết nào đọc được")
    result = _model().generate(expand_numbers(text), speed=speed)
    signal = np.asarray(result.samples, dtype=np.float64)
    if not len(signal):
        raise ValueError("Văn bản không có âm tiết nào đọc được")
    return audio.resample(signal, result.sample_rate, lpc.RATE)


def synthesize(text: str, speed: float = 1.0, pitch: float = 1.0) -> np.ndarray:
    output = convert(reference(text, speed), pitch=pitch)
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
