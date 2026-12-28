"""Đo độ dễ hiểu của tiếng nói tổng hợp bằng chính bộ nhận dạng của đồ án.

    python -m xltn.tts.evaluate build/asr

So độ chính xác trên bản ghi gốc với bản dựng lại từ pitch + LPC, đo 15 lệnh do giọng
quy tắc đọc, rồi đo tỷ lệ từ sai (WER) của từng giọng trên câu tự do. Đây là phép đo tự động, không thay cho việc cho người nghe chấm.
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
from ..asr.recognize import Recognizer, word_errors
from ..asr.speech import transcribe
from . import lpc, natural
from .synthesize import VOICES, synthesize
from .vocoder import convert

SENTENCES = [
    "hôm nay trời nắng đẹp chúng tôi đi học ở trường đại học",
    "bạn vừa nhận được một triệu năm trăm nghìn đồng từ ngân hàng",
    "nhận dạng tiếng nói là một bài toán khó nhưng rất thú vị",
    "buổi sáng con chim hót ngoài vườn làm tôi thức dậy sớm",
    "quyển sách này kể về lịch sử nước ta qua nhiều thế kỷ",
    "mưa lớn khiến đường phố ngập nước và xe cộ đi lại khó khăn",
    "xin vui lòng khóa cửa và tắt đèn trước khi ra khỏi phòng",
    "cuối tuần này gia đình tôi sẽ về quê thăm ông bà",
]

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
    speakers = {"quy_tac_nam": lambda text: synthesize(text, VOICES["nam"]),
                "quy_tac_nu": lambda text: synthesize(text, VOICES["nu"]),
                "tu_nhien_lpc": natural.synthesize,
                "mang_no_ron_goc": natural.reference}
    words = sum(len(text.split()) for text in SENTENCES)
    report["sentence_wer"] = {
        name: round(sum(word_errors(text.split(), transcribe(speak(text)).split())
                        for text in SENTENCES) / words, 4)
        for name, speak in speakers.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    report = evaluate(parser.parse_args().database)
    Path("results").mkdir(exist_ok=True)
    Path("results/tts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
