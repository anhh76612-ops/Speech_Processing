"""Đo độ dễ hiểu của tiếng nói tổng hợp bằng chính bộ nhận dạng của đồ án.

    python -m xltn.tts.evaluate build/asr

So độ chính xác trên bản ghi gốc với bản dựng lại từ pitch + LPC, rồi đo 15 lệnh do
phần đọc văn bản tạo ra. Đây là phép đo tự động, không thay cho việc cho người nghe chấm.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import audio
from ..asr.commands import COMMANDS, RATE
from ..asr.recognize import Recognizer
from . import lpc
from .synthesize import VOICES, synthesize
from .vocoder import convert

_recognizer: Recognizer | None = None


def _correct(signal: np.ndarray, text: str) -> bool:
    global _recognizer
    _recognizer = _recognizer or Recognizer()
    return _recognizer.recognize(audio.resample(signal, lpc.RATE, RATE)).command == text


def _compare(item: tuple[Path, str]) -> tuple[bool, bool]:
    path, text = item
    signal = audio.load(path, lpc.RATE)
    return _correct(signal, text), _correct(convert(signal), text)


def evaluate(database: Path) -> dict:
    lines = (database / "etc" / "vi_test.transcription").read_text(encoding="utf-8").splitlines()
    pairs = [re.fullmatch(r"<s> (.*) </s> \((.*)\)", line).groups() for line in lines]
    with ProcessPoolExecutor() as pool:
        scores = np.mean(list(pool.map(
            _compare, [(database / "wav" / f"{name}.wav", text) for text, name in pairs],
            chunksize=16)), axis=0)
    report = {"utterances": len(pairs), "original_accuracy": round(float(scores[0]), 4),
              "lpc_resynthesis_accuracy": round(float(scores[1]), 4)}
    for voice, base in VOICES.items():
        correct = sum(_correct(synthesize(text, base), text) for text in COMMANDS.values())
        report[f"text_to_speech_{voice}"] = f"{correct}/{len(COMMANDS)}"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    report = evaluate(parser.parse_args().database)
    Path("results").mkdir(exist_ok=True)
    Path("results/tts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
