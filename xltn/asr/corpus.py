"""Ghép FLEURS (câu tự do) và VSC_FU (lệnh ngắn) thành dữ liệu huấn luyện cho SphinxTrain.

    python -m xltn.asr.corpus --fleurs data/fleurs/vi_vn --vsc data/VSC_FU --out build/asr
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import audio
from ..config import CONFIG
from .features import HOP, RATE, extract, write_mfc
from .lexicon import pronounce, tokens

NAME = "vi"
SPLITS = ("train", "dev", "test")
# Tên thư mục trong VSC_FU là tiếng Anh; đây là câu mà người nói được yêu cầu đọc.
VSC_PROMPTS = {
    "Turn on light": "bật đèn", "Turn off light": "tắt đèn",
    "Turn on air conditioner": "bật điều hòa", "Turn off air conditioner": "tắt điều hòa",
    "Turn on fan": "bật quạt", "Turn off fan": "tắt quạt",
    "Turn on TV": "bật ti vi", "Turn off TV": "tắt ti vi",
    "Open door": "mở cửa", "Close door": "đóng cửa", "Lock door": "khóa cửa",
    "Open gate": "mở cổng", "Close gate": "đóng cổng", "Lock gate": "khóa cổng",
    "Doraemon": "đô rê mon",
}


class Item(NamedTuple):
    corpus: str
    split: str
    name: str
    path: Path
    text: str
    warp: float = 1.0  # khác 1 là bản sao giả lập người nói khác
    noise_db: float | None = None


def fleurs(root: Path) -> list[Item]:
    items = []
    for split in SPLITS:
        with open(root / f"{split}.tsv", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                name = f"fleurs/{split}/{Path(row[1]).stem}"
                items.append(Item("fleurs", split, name, root / "audio" / split / row[1],
                                  " ".join(tokens(row[2]))))
    return items


def vsc(root: Path) -> list[Item]:
    """Chia theo người nói. Tệp nằm ở hai người nói bị bỏ cả hai bản để không lộ dữ liệu."""
    settings = CONFIG["asr"]["train"]
    split_of = {settings["dev_digit"]: "dev", settings["test_digit"]: "test"}
    paths = sorted(root.glob("Data Raw*/N*/*/*.wav"))
    digests = [hashlib.md5(path.read_bytes()).hexdigest() for path in paths]
    copies = Counter(digests)
    items = []
    for path, digest in zip(paths, digests):
        if copies[digest] > 1:
            continue
        speaker, label = path.parts[-3], path.parts[-2]
        split = split_of.get(int(speaker[1:]) % 10, "train")
        name = f"vsc/{speaker}/{label.replace(' ', '_')}_{path.stem}"
        items.append(Item("vsc", split, name, path, VSC_PROMPTS[label]))
    return items


def augment(items: list[Item]) -> list[Item]:
    """Thêm bản sao của câu huấn luyện với khoang miệng co giãn và nhiễu nền ngẫu nhiên.

    FLEURS tiếng Việt có rất ít người nói, nên không làm bước này thì mô hình chỉ thuộc giọng họ.
    """
    settings = CONFIG["asr"]["train"]
    rng = np.random.default_rng(settings["seed"])
    copies = []
    for index in range(settings["warped_copies"]):
        for item in items:
            if item.split == "train" and item.corpus == "fleurs":
                copies.append(item._replace(
                    name=f"{item.name}_{index}", warp=round(float(rng.uniform(*settings["warp"])), 2),
                    noise_db=float(rng.uniform(*settings["noise_db"]))))
    return items + copies


def _write_features(job: tuple[Item, Path]) -> int:
    item, target = job
    signal = audio.load(item.path, RATE)
    if item.noise_db is not None:
        noise = np.random.default_rng(len(signal)).standard_normal(len(signal))
        signal = signal + noise * signal.std() * 10 ** (-item.noise_db / 20)
    features = extract(signal, warp=item.warp)
    write_mfc(target, features)
    return len(features)


def prepare(items: list[Item], out: Path) -> dict:
    jobs = []
    for item in items:
        target = out / "feat" / f"{item.name}.mfc"
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((item, target))
    with ProcessPoolExecutor() as pool:
        lengths = list(pool.map(_write_features, jobs, chunksize=32))

    etc = out / "etc"
    etc.mkdir(parents=True, exist_ok=True)
    words = {word for item in items for word in item.text.split()}
    lexicon = {word: pronounce(word) for word in sorted(words)}
    lines = [f"{word} {' '.join(phones)}\n" for word, phones in lexicon.items()]
    (etc / f"{NAME}.dic").write_text("".join(lines), encoding="utf-8")
    trained = {p for item in items if item.split == "train"
               for word in item.text.split() for p in lexicon[word]}
    (etc / f"{NAME}.phone").write_text("".join(f"{p}\n" for p in sorted(trained | {"SIL"})))
    (etc / f"{NAME}.filler").write_text("<s> SIL\n</s> SIL\n<sil> SIL\n")

    # Để phần đánh giá đọc lại đúng tệp gốc, đi qua cùng đường xử lý như người dùng thật.
    (out / "sources.json").write_text(
        json.dumps({i.name: str(i.path.resolve()) for i in items}), encoding="utf-8")

    stats = {}
    for split in SPLITS:
        chosen = [item for item in items if item.split == split]
        (etc / f"{NAME}_{split}.fileids").write_text("".join(f"{i.name}\n" for i in chosen))
        (etc / f"{NAME}_{split}.transcription").write_text(
            "".join(f"<s> {i.text} </s> ({i.name})\n" for i in chosen), encoding="utf-8")
        for corpus in ("fleurs", "vsc"):
            frames = [n for i, n in zip(items, lengths) if (i.split, i.corpus) == (split, corpus)]
            stats[f"{corpus}_{split}"] = {
                "utterances": len(frames), "hours": round(sum(frames) * HOP / RATE / 3600, 2)}
    return stats


def read_split(out: Path, split: str, corpus: str) -> list[tuple[str, str]]:
    """Danh sách (tên, câu đúng) của một tập đã chuẩn bị."""
    pairs = []
    path = out / "etc" / f"{NAME}_{split}.transcription"
    for line in path.read_text(encoding="utf-8").splitlines():
        text, _, name = line.rpartition(" </s> (")
        name = name.rstrip(")")
        if name.startswith(corpus + "/"):
            pairs.append((name, text.removeprefix("<s> ")))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleurs", type=Path, required=True)
    parser.add_argument("--vsc", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("build/asr"))
    args = parser.parse_args()
    print(json.dumps(prepare(augment(fleurs(args.fleurs) + vsc(args.vsc)), args.out), indent=2))
