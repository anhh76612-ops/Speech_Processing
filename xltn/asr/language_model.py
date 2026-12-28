"""Mô hình ngôn ngữ trigram theo âm tiết, làm trơn Kneser-Ney nội suy, ghi dạng ARPA.

    python -m xltn.asr.language_model thu_muc_van_ban --out models/asr
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pocketsphinx import NGramModel

from ..config import CONFIG
from ..vietnamese import expand_numbers
from .lexicon import is_vietnamese, pronounce

SETTINGS = CONFIG["asr"]["language_model"]
START, END = "<s>", "</s>"
SENTENCE_BREAK = re.compile(r"[.!?;:\n\r…]+")
WORD = re.compile(r"[^\W\d_]+")


def _read(path: Path) -> str:
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return data.decode(encoding, errors="ignore")


def _sentences(path: Path) -> list[str]:
    # Đọc số trước khi tách câu, để dấu chấm trong 1.500.000 không bị coi là hết câu.
    text = expand_numbers(_read(path)).lower()
    return [" ".join(WORD.findall(part)) for part in SENTENCE_BREAK.split(text)]


def read_corpus(folder: Path) -> list[list[str]]:
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    with ProcessPoolExecutor() as pool:
        batches = pool.map(_sentences, paths, chunksize=64)
        # Báo chí hay đăng lại nguyên văn, nên mỗi câu chỉ tính một lần.
        unique = {sentence for batch in batches for sentence in batch}
    return [sentence.split() for sentence in sorted(unique) if sentence.count(" ") >= 2]


def build_vocabulary(sentences: list[list[str]]) -> list[str]:
    counts = Counter(word for sentence in sentences for word in sentence)
    return sorted(word for word, n in counts.items()
                  if n >= SETTINGS["min_word_count"] and is_vietnamese(word))


def _count(keys: np.ndarray, minimum: int = 1) -> tuple[np.ndarray, np.ndarray]:
    values, counts = np.unique(keys, return_counts=True)
    kept = counts >= minimum
    return values[kept], counts[kept]


def _lookup(keys: np.ndarray, values: np.ndarray, wanted: np.ndarray, default: float) -> np.ndarray:
    position = np.clip(np.searchsorted(keys, wanted), 0, len(keys) - 1)
    return np.where(keys[position] == wanted, values[position], default)


def _smooth(keys, counts, totals_of, base, lower):
    """Trừ hao tuyệt đối rồi nội suy với bậc thấp hơn.

    `keys` = lịch sử * base + từ. Trả về (xác suất, các lịch sử, trọng số lùi của chúng).
    """
    ones, twos = (counts == 1).sum(), (counts == 2).sum()
    discount = ones / (ones + 2 * twos) if ones and twos else 0.75
    history = keys // base
    kept = np.maximum(counts - discount, 0) / totals_of(history)
    unique, start = np.unique(history, return_index=True)
    mass = np.add.reduceat(kept, start)
    backoff = np.clip(1 - mass, 1e-7, 1)
    share = np.repeat(backoff, np.diff(np.append(start, len(keys))))
    return kept + share * lower, unique, backoff


def train(sentences: list[list[str]], vocabulary: list[str], path: Path) -> dict:
    """Ước lượng trigram và ghi ARPA. Từ ngoài từ vựng làm đứt chuỗi thay vì bị nối tắt."""
    names = [START, END] + vocabulary
    ids = {name: i for i, name in enumerate(names)}
    base = len(names)
    stream: list[int] = []
    for sentence in sentences:
        stream.append(0)
        stream += [ids.get(word, -1) for word in sentence]
        stream += [1, -1]
    words = np.array(stream, dtype=np.int64)

    second = words[1:]
    pair_ok = (words[:-1] >= 0) & (second >= 0)
    pairs = words[:-1] * base + second
    triple_ok = pair_ok[:-1] & pair_ok[1:]
    triples = pairs[:-1] * base + words[2:]
    all_triples = triples[triple_ok]

    tri_all, tri_counts_all = _count(all_triples)
    pair_all, pair_counts_all = _count(pairs[pair_ok])
    # Bậc thấp dùng số ngữ cảnh khác nhau đứng trước (đặc trưng của Kneser-Ney);
    # riêng cặp bắt đầu bằng <s> không có gì đứng trước nên giữ số lần xuất hiện.
    keys, contexts = np.unique(tri_all % (base * base), return_counts=True)
    continuation = np.where(pair_all // base == 0, pair_counts_all,
                            _lookup(keys, contexts, pair_all, 0))
    uni_words, uni_contexts = np.unique(pair_all % base, return_counts=True)
    unigram = np.full(base, 0.5)
    unigram[uni_words] += uni_contexts
    unigram[0] = 0
    unigram /= unigram.sum()

    frequent = (pair_counts_all >= SETTINGS["min_bigram_count"]) & (continuation > 0)
    bigrams, bi_counts = pair_all[frequent], continuation[frequent]
    bi_totals = np.bincount(pair_all // base, weights=continuation, minlength=base)
    bi_prob, bi_history, bi_backoff = _smooth(
        bigrams, bi_counts, lambda h: bi_totals[h], base, unigram[bigrams % base])

    pair_history, pair_total = np.unique(tri_all // base, return_inverse=True)
    pair_total = np.bincount(pair_total, weights=tri_counts_all)
    chosen = tri_counts_all >= SETTINGS["min_trigram_count"]
    # ARPA cần mọi tiền tố và hậu tố của trigram đều có mặt ở bậc hai.
    chosen &= np.isin(tri_all // base, bigrams) & np.isin(tri_all % (base * base), bigrams)
    trigrams, tri_counts = tri_all[chosen], tri_counts_all[chosen]
    tri_prob, tri_history, tri_backoff = _smooth(
        trigrams, tri_counts, lambda h: _lookup(pair_history, pair_total, h, 1), base,
        _lookup(bigrams, bi_prob, trigrams % (base * base), 1e-9))

    uni_backoff = np.ones(base)
    uni_backoff[bi_history] = bi_backoff
    bi_weights = _lookup(tri_history, tri_backoff, bigrams, 1.0)
    log = lambda p: np.log10(np.maximum(p, 1e-9))
    with open(path, "w", encoding="utf-8") as out:
        out.write(f"\\data\\\nngram 1={base}\nngram 2={len(bigrams)}\nngram 3={len(trigrams)}\n")
        out.write("\n\\1-grams:\n")
        unigram[0] = 1e-9
        for name, p, b in zip(names, log(unigram), log(uni_backoff)):
            out.write(f"{p:.4f}\t{name}\t{b:.4f}\n")
        out.write("\n\\2-grams:\n")
        for key, p, b in zip(bigrams.tolist(), log(bi_prob), log(bi_weights)):
            out.write(f"{p:.4f}\t{names[key // base]} {names[key % base]}\t{b:.4f}\n")
        out.write("\n\\3-grams:\n")
        for key, p in zip(trigrams.tolist(), log(tri_prob)):
            first, rest = divmod(key, base * base)
            out.write(f"{p:.4f}\t{names[first]} {names[rest // base]} {names[rest % base]}\n")
        out.write("\n\\end\\\n")
    return {"sentences": len(sentences), "words": int((words > 1).sum()), "vocabulary": base - 2,
            "bigrams": len(bigrams), "trigrams": len(trigrams)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", type=Path)
    parser.add_argument("--out", type=Path, default=Path("models/asr"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = read_corpus(args.texts)
    vocabulary = build_vocabulary(corpus)
    (args.out / "vi.dic").write_text(
        "".join(f"{word} {' '.join(pronounce(word))}\n" for word in vocabulary), encoding="utf-8")
    print(train(corpus, vocabulary, args.out / "vi.arpa"))
    # Dạng nhị phân nhỏ hơn 4 lần và nạp nhanh hơn.
    NGramModel.readfile(str(args.out / "vi.arpa")).write(str(args.out / "vi.lm.bin"))
    (args.out / "vi.arpa").unlink()
