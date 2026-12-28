"""Chuyển VSC_FU thành cơ sở dữ liệu huấn luyện cho SphinxTrain.

    python -m xltn.asr.prepare data/VSC_FU build/asr
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .. import audio
from ..vietnamese import parse
from .commands import COMMANDS, RATE

NAME = "vi"
MIN_SECONDS = 0.4
MIN_PEAK = 0.01


def split_of(speaker: str) -> str:
    """Chia theo người nói (80/10/10), nên không ai xuất hiện ở hai tập."""
    return {0: "test", 5: "dev"}.get(int(speaker.lstrip("N")) % 10, "train")


def dictionary() -> dict[str, list[str]]:
    words = sorted({word for text in COMMANDS.values() for word in text.split()})
    return {word: parse(word).phones() for word in words}


def grammar() -> str:
    choices = " | ".join(COMMANDS.values())
    return f"#JSGF V1.0 UTF-8;\ngrammar commands;\npublic <command> = {choices};\n"


def write_language(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"{word} {' '.join(phones)}" for word, phones in dictionary().items()]
    (folder / f"{NAME}.dic").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / f"{NAME}.gram").write_text(grammar(), encoding="utf-8")


def prepare(source: Path, target: Path) -> dict:
    etc = target / "etc"
    write_language(etc)
    phones = sorted({p for ps in dictionary().values() for p in ps} | {"SIL"})
    (etc / f"{NAME}.phone").write_text("\n".join(phones) + "\n")
    (etc / f"{NAME}.filler").write_text("<s> SIL\n</s> SIL\n<sil> SIL\n")

    splits = {"train": [], "dev": [], "test": []}
    skipped = 0
    paths = sorted(source.glob("Data Raw*/N*/*/*.wav"))
    # Vài tệp nằm ở hai người nói khác nhau. Bỏ cả hai bản để tập kiểm tra không bị lộ.
    digests = {path: hashlib.md5(path.read_bytes()).hexdigest() for path in paths}
    copies = Counter(digests.values())
    for path in paths:
        if copies[digests[path]] > 1:
            skipped += 1
            continue
        speaker, label = path.parts[-3], path.parts[-2]
        try:
            signal = audio.load(path, RATE)
        except Exception:
            skipped += 1
            continue
        if len(signal) < MIN_SECONDS * RATE or np.abs(signal).max() < MIN_PEAK:
            skipped += 1
            continue
        split = split_of(speaker)
        name = f"{speaker}/{label.replace(' ', '_')}_{path.stem}"
        wav = target / "wav" / f"{name}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        audio.save(wav, audio.dither(audio.trim_silence(signal, RATE)), RATE)
        splits[split].append((name, COMMANDS[label]))

    for split, items in splits.items():
        (etc / f"{NAME}_{split}.fileids").write_text("".join(f"{n}\n" for n, _ in items))
        (etc / f"{NAME}_{split}.transcription").write_text(
            "".join(f"<s> {text} </s> ({name})\n" for name, text in items), encoding="utf-8")
    stats = {split: {"utterances": len(items), "speakers": len({n.split('/')[0] for n, _ in items})}
             for split, items in splits.items()}
    stats["skipped"] = skipped
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.target), indent=2))
