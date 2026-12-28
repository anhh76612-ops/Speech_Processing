"""Tạo dữ liệu học cho giọng đọc: chọn câu phủ nhiều âm, rồi cho giọng mẫu đọc.

    python -m xltn.tts.corpus thu_muc_van_ban --out build/tts --sentences 2000

Giọng mẫu là mô hình có sẵn VAIS-1000. Thay các tệp .wav bằng bản thu của người thật
(cùng tên, cùng nội dung trong sentences.txt) là học được giọng người đó.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import audio
from ..asr.language_model import read_corpus
from ..vietnamese import parse
from .lpc import RATE

WORDS = range(5, 15)


def units(words: list[str]) -> set[tuple]:
    """Các cặp âm vị liền nhau trong câu, kể cả qua ranh giới từ."""
    phones = ["|"] + [p for word in words for p in parse(word).phones()] + ["|"]
    return set(zip(phones, phones[1:]))


def select(sentences: list[list[str]], count: int) -> list[list[str]]:
    """Tham lam: mỗi lượt lấy những câu có nhiều cặp âm còn hiếm nhất trong tập đã chọn."""
    pool = []
    for words in sentences:
        if len(words) in WORDS:
            try:
                pool.append((words, units(words)))
            except ValueError:
                continue
    step = max(1, len(pool) // (count * 20))
    pool = pool[::step]
    seen: Counter = Counter()
    chosen: list[list[str]] = []
    while len(chosen) < count and pool:
        pool.sort(key=lambda item: sum(1 / (1 + seen[u]) ** 2 for u in item[1]) / len(item[0]) ** 0.5,
                  reverse=True)
        batch, pool = pool[:max(1, count // 40)], pool[max(1, count // 40):]
        for words, found in batch:
            chosen.append(words)
            seen.update(found)
    return chosen[:count]


def _speak(job: tuple[Path, str]) -> None:
    from .natural import reference
    path, text = job
    if not path.exists():
        audio.save(path, reference(text), RATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/tts"))
    parser.add_argument("--sentences", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    (args.out / "wav").mkdir(parents=True, exist_ok=True)
    lines = [" ".join(words) for words in select(read_corpus(args.texts), args.sentences)]
    (args.out / "sentences.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    jobs = [(args.out / "wav" / f"{i:05d}.wav", text) for i, text in enumerate(lines)]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(_speak, jobs, chunksize=8))
    print(f"{len(lines)} câu, "
          f"{len({u for line in lines for u in units(line.split())})} cặp âm vị")
