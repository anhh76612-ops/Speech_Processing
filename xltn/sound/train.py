"""Trích đặc trưng ESC-50, kiểm định chéo 5 phần theo cách chia gốc rồi lưu mô hình.

    python -m xltn.sound.train data/ESC-50
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from .. import audio
from .classify import MODEL, build_model
from .features import RATE, extract
from .labels import NAMES, group_of


def _features(folder: Path, name: str) -> np.ndarray:
    return extract(audio.load(folder / name, RATE)).astype(np.float32)


def load_dataset(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(root / "meta" / "esc50.csv", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["category"] in NAMES]
    with ProcessPoolExecutor() as pool:
        features = list(pool.map(partial(_features, root / "audio"),
                                 [row["filename"] for row in rows], chunksize=16))
    return (np.array(features), np.array([row["category"] for row in rows]),
            np.array([int(row["fold"]) for row in rows]))


def cross_validate(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict:
    predicted = np.empty_like(y)
    for fold in np.unique(folds):
        test = folds == fold
        predicted[test] = build_model().fit(X[~test], y[~test]).predict(X[test])
    groups = np.vectorize(group_of)
    report = classification_report(y, predicted, output_dict=True, zero_division=0)
    return {
        "clips": len(y),
        "classes": len(NAMES),
        "accuracy": round(float((predicted == y).mean()), 4),
        "accuracy_per_fold": [round(float((predicted == y)[folds == f].mean()), 4)
                              for f in np.unique(folds)],
        "group_accuracy": round(float((groups(predicted) == groups(y)).mean()), 4),
        "recall_per_class": {NAMES[k]: round(report[k]["recall"], 3) for k in NAMES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/sound.json"))
    args = parser.parse_args()
    X, y, folds = load_dataset(args.dataset)
    report = cross_validate(X, y, folds)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL, X=X, y=y)
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
