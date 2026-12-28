"""Đánh giá mô hình nhận dạng trên những người nói không có trong tập huấn luyện.

    python -m xltn.asr.evaluate build/asr --others data/ESC-50/audio
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import audio
from .commands import RATE
from .recognize import Recognizer, word_errors

_recognizer: Recognizer | None = None


def _run(path: Path):
    global _recognizer
    _recognizer = _recognizer or Recognizer()
    signal = audio.load(path, RATE)
    result = _recognizer.recognize(signal)
    return result.command, result


def evaluate(database: Path, others: Path | None, split: str = "test") -> dict:
    lines = (database / "etc" / f"vi_{split}.transcription").read_text(encoding="utf-8").splitlines()
    items = [re.fullmatch(r"<s> (.*) </s> \((.*)\)", line).groups() for line in lines]
    with ProcessPoolExecutor() as pool:
        outputs = list(pool.map(_run, [database / "wav" / f"{n}.wav" for _, n in items],
                                chunksize=16))
        noise = sorted(others.glob("*.wav"))[::10] if others else []
        noise_outputs = list(pool.map(_run, noise, chunksize=8))

    total_words = sum(len(text.split()) for text, _ in items)
    correct = rejected = command_errors = free_errors = 0
    confusions: Counter = Counter()
    for (text, _), (forced, result) in zip(items, outputs):
        correct += forced == text
        rejected += not result.accepted
        command_errors += word_errors(text.split(), forced.split())
        free_errors += word_errors(text.split(), result.free_text.split())
        if forced != text:
            confusions[f"{text} -> {forced or '(rỗng)'}"] += 1
    report = {
        "split": split,
        "utterances": len(items),
        "command_accuracy": round(correct / len(items), 4),
        "word_error_rate_commands": round(command_errors / total_words, 4),
        "word_error_rate_free_words": round(free_errors / total_words, 4),
        "accepted_and_correct": round(
            sum(r.text == text for (text, _), (_, r) in zip(items, outputs)) / len(items), 4),
        "speech_rejected": round(rejected / len(items), 4),
        "top_confusions": dict(confusions.most_common(8)),
    }
    if noise:
        report["non_speech_clips"] = len(noise)
        report["non_speech_accepted"] = round(
            sum(r.accepted for _, r in noise_outputs) / len(noise), 4)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--others", type=Path, help="thư mục âm thanh không phải tiếng nói")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--output", type=Path, default=Path("results/asr.json"))
    args = parser.parse_args()
    report = evaluate(args.database, args.others, args.split)
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
