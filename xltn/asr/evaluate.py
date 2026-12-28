"""Dò tham số giải mã trên tập dev, rồi đánh giá trên tập kiểm tra.

    python -m xltn.asr.evaluate build/asr --others data/ESC-50/audio --tune
    python -m xltn.asr.evaluate build/asr --others data/ESC-50/audio
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import audio
from ..config import ROOT
from .corpus import read_split
from .features import PAD_SECONDS, RATE, extract
from .recognize import MODEL, Recognizer, agreement, word_errors

EXCERPT_SECONDS = 1.5  # độ dài thường gặp của một câu lệnh
_cache: dict[str, Recognizer] = {}


def _recognizer(settings: dict) -> Recognizer:
    key = json.dumps(settings, sort_keys=True)
    if key not in _cache:
        _cache.clear()
        _cache[key] = Recognizer(**settings)
    return _cache[key]


def _run(job: tuple[Path, dict, bool, bool]) -> tuple[str, str]:
    """(câu tự do, lệnh gần nhất trước khi áp ngưỡng từ chối)"""
    path, settings, commands, excerpt = job
    signal = audio.load(path, RATE)
    if excerpt:
        start = max(0, (len(signal) - round(EXCERPT_SECONDS * RATE)) // 2)
        signal = signal[start:start + round(EXCERPT_SECONDS * RATE)]
    recognizer, features = _recognizer(settings), extract(signal, PAD_SECONDS)
    free = recognizer._decode(features, recognizer._free)
    return free, recognizer._decode(features, "commands") if commands else ""


def decode(paths: list[Path], settings: dict, commands: bool,
           excerpt: bool = False) -> list[tuple[str, str]]:
    """`excerpt`: chỉ lấy một đoạn giữa câu dài cỡ một lệnh, để thử xem có bị nhận nhầm không."""
    with ProcessPoolExecutor() as pool:
        return list(pool.map(_run, [(p, settings, commands, excerpt) for p in paths], chunksize=8))


def word_error_rate(texts: list[str], heard: list[str]) -> float:
    if len(texts) != len(heard):
        raise ValueError("Số câu đúng và số câu nghe được khác nhau")
    errors = sum(word_errors(t.split(), h.split()) for t, h in zip(texts, heard))
    return errors / sum(len(t.split()) for t in texts)


def _files(database: Path, split: str, corpus: str) -> tuple[list[Path], list[str]]:
    names, texts = zip(*read_split(database, split, corpus))
    sources = json.loads((database / "sources.json").read_text())
    return [Path(sources[name]) for name in names], list(texts)


def _noises(folder: Path, part: int) -> list[Path]:
    """Một phần mười số tệp; phần dùng để dò ngưỡng và phần dùng để chấm không trùng nhau."""
    return sorted(folder.glob("*.wav"))[part::10]


def tune(database: Path, others: Path) -> dict:
    """Trọng số ngôn ngữ và phạt chèn từ theo WER câu tự do; ngưỡng từ chối theo lệnh."""
    paths, texts = _files(database, "dev", "fleurs")
    paths_part, texts_part = paths[::3], texts[::3]

    def error(settings: dict) -> float:
        heard = [free for free, _ in decode(paths_part, settings, False)]
        rate = word_error_rate(texts_part, heard)
        print(settings, round(rate, 4), flush=True)
        return rate

    # Dò lần lượt từng tham số để không phải thử mọi tổ hợp.
    best = {"wip": 0.3}
    best |= {"lw": min((4.5, 6.0, 8.0, 10.0), key=lambda lw: error(best | {"lw": lw}))}
    best |= {"wip": min((0.1, 0.3, 0.6), key=lambda wip: error(best | {"wip": wip}))}

    # Ngưỡng từ chối: cân bằng giữa lệnh thật bị bỏ sót và lời nói khác, tiếng ồn bị nhận nhầm.
    def agreements(outputs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([agreement(best, free) if best else 0 for free, best in outputs])

    spoken = agreements(decode(_files(database, "dev", "vsc")[0], best, True))
    speech = agreements(decode(paths, best, True, True))
    noise = agreements(decode(_noises(others, 5), best, True))
    grid = np.linspace(0, 1, 41)
    cost = [(spoken < t).mean() + ((speech >= t).mean() + (noise >= t).mean()) / 2 for t in grid]
    best["min_agreement"] = round(float(grid[int(np.argmin(cost))]), 3)
    return best


def evaluate(database: Path, others: Path, split: str) -> dict:
    paths, texts = _files(database, split, "fleurs")
    sentences = decode(paths, {}, False)
    free = [heard for heard, _ in sentences]
    threshold = json.loads((MODEL / "decoder.json").read_text())["min_agreement"]

    excerpts = decode(paths, {}, True, True)

    def accepted(pair): return bool(pair[1]) and agreement(pair[1], pair[0]) >= threshold

    command_paths, commands = _files(database, split, "vsc")
    outputs = decode(command_paths, {}, True)
    confusions = Counter(f"{text} -> {best or '(rỗng)'}"
                         for text, (_, best) in zip(commands, outputs) if best != text)
    report = {
        "split": split,
        "sentences": len(texts),
        "sentence_word_error_rate": round(word_error_rate(texts, free), 4),
        "commands": len(commands),
        "command_accuracy": round(np.mean([b == t for t, (_, b) in zip(commands, outputs)]), 4),
        "command_accepted_and_correct": round(
            np.mean([o[1] == t and accepted(o) for t, o in zip(commands, outputs)]), 4),
        "other_speech_mistaken_for_command": round(np.mean([accepted(o) for o in excerpts]), 4),
        "non_speech_mistaken_for_command": round(
            np.mean([accepted(o) for o in decode(_noises(others, 0), {}, True)]), 4),
        "top_confusions": dict(confusions.most_common(8)),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("database", type=Path)
    parser.add_argument("--tune", action="store_true", help="dò tham số trên tập dev rồi lưu")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--others", type=Path, required=True,
                        help="thư mục âm thanh không phải tiếng nói, ví dụ ESC-50/audio")
    args = parser.parse_args()
    if args.tune:
        chosen = tune(args.database, args.others)
        (MODEL / "decoder.json").write_text(json.dumps(chosen, indent=2) + "\n")
        print(chosen)
    else:
        result = evaluate(args.database, args.others, args.split)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / f"asr_{args.split}.json").write_text(text + "\n", encoding="utf-8")
        print(text)
