"""Đo độ dễ hiểu của tiếng nói tổng hợp bằng một bộ nhận dạng độc lập (Zipformer).

    python -m xltn.tts.evaluate build/asr --sentences 100

Các câu lấy từ tập kiểm tra FLEURS, không câu nào có trong dữ liệu học của giọng đọc.
Hàng `recording` là WER trên bản thu của người thật, tức mức sai của chính bộ nhận dạng.
Đây là phép đo tự động, không thay cho việc cho người nghe chấm.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import audio
from ..asr.corpus import read_split
from ..asr.evaluate import word_error_rate
from ..asr.speech import RATE, transcribe
from ..config import ROOT
from . import lpc, natural
from .synthesize import synthesize
from .vocoder import convert


def _original(path: str, _: str) -> np.ndarray:
    return audio.load(path, lpc.RATE)


def _rebuilt(path: str, _: str) -> np.ndarray:
    return convert(audio.load(path, lpc.RATE))


def _trained(_: str, text: str) -> np.ndarray:
    return synthesize(text)


def _neural_lpc(_: str, text: str) -> np.ndarray:
    return natural.synthesize(text)


def _neural(_: str, text: str) -> np.ndarray:
    return natural.reference(text)


SOURCES: dict[str, Callable[[str, str], np.ndarray]] = {
    "recording": _original, "recording_rebuilt_from_lpc": _rebuilt,
    "trained_voice": _trained, "pretrained_voice_through_lpc": _neural_lpc,
    "pretrained_voice": _neural,
}


def _hear(job: tuple[str, str, str]) -> str:
    source, path, text = job
    return transcribe(audio.resample(SOURCES[source](path, text), lpc.RATE, RATE))


def evaluate(database: Path, count: int) -> dict:
    pairs = read_split(database, "test", "fleurs")
    # Mỗi câu có vài người đọc: chỉ lấy một bản cho mỗi câu, rải đều trên cả tập.
    unique = list({text: name for name, text in pairs}.items())
    unique = unique[::max(1, len(unique) // count)][:count]
    paths = json.loads((database / "sources.json").read_text())
    texts = [text for text, _ in unique]
    report: dict = {"sentences": len(texts)}
    with ProcessPoolExecutor() as pool:
        for source in SOURCES:
            jobs = [(source, paths[name], text) for text, name in unique]
            report[source] = round(word_error_rate(texts, list(pool.map(_hear, jobs))), 4)
            print(source, report[source], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("database", type=Path)
    parser.add_argument("--sentences", type=int, default=100)
    args = parser.parse_args()
    result = evaluate(args.database, args.sentences)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tts.json").write_text(json.dumps(result, indent=2) + "\n")
