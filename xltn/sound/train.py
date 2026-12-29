"""Huấn luyện SVM + CNN trên ESC-50 và đánh giá bằng kiểm định chéo lồng nhau.

    pip install torch onnx
    python -m xltn.sound.train data/ESC-50

Mỗi phần kiểm tra chỉ dùng để chấm điểm: tham số SVM, trọng số ghép và ngưỡng "âm thanh khác"
đều được dò trên bốn phần còn lại.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, PredefinedSplit

from .. import audio
from ..config import CONFIG, ROOT
from ..runtime import num_threads, torch_device
from .classify import MODEL, combine, svm_pipeline, svm_scores
from .features import RATE, extract, log_mel
from .labels import GROUP_OF, NAMES, OTHER

GRID = {f"svc__{name}": values for name, values in CONFIG["sound"]["svm_grid"].items()}


def _features(folder: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    signal = audio.load(folder / name, RATE)
    return extract(signal).astype(np.float32), log_mel(signal)


def load_dataset(root: Path):
    with open(root / "meta" / "esc50.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with ProcessPoolExecutor() as pool:
        vectors, mels = zip(*pool.map(partial(_features, root / "audio"),
                                      [row["filename"] for row in rows], chunksize=16))
    return (np.array(vectors), list(mels), np.array([row["category"] for row in rows]),
            np.array([int(row["fold"]) for row in rows]))


def fit_svm(X, y, folds):
    search = GridSearchCV(svm_pipeline(), GRID, cv=PredefinedSplit(folds), n_jobs=-1)
    return search.fit(X, y)


def choose(svm: np.ndarray, cnn: np.ndarray, y: np.ndarray, classes: np.ndarray) -> dict:
    """Dò trọng số ghép và ngưỡng từ chối từ điểm số ngoài mẫu."""
    listed = np.isin(y, list(NAMES))
    weights = np.linspace(0, 1, 21)
    accuracy = [(classes[combine(svm, cnn, w).argmax(1)] == y).mean() for w in weights]
    weight = float(weights[int(np.argmax(accuracy))])
    unlisted = other_probability(combine(svm, cnn, weight), classes)
    grid = np.linspace(0.05, 0.95, 37)
    if listed.all():  # mọi lớp đều có tên thì không cần từ chối lớp nào
        return {"cnn_weight": round(weight, 3), "other_threshold": 1.0}
    balanced = [((unlisted[listed] < t).mean() + (unlisted[~listed] >= t).mean()) / 2 for t in grid]
    return {"cnn_weight": round(weight, 3),
            "other_threshold": round(float(grid[int(np.argmax(balanced))]), 3)}


def other_probability(probabilities: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return probabilities[:, ~np.isin(classes, list(NAMES))].sum(1)


def _run_cnn(train: list, labels: np.ndarray, test: list, classes: int,
             threads: int | None = None) -> np.ndarray:
    from . import cnn
    return np.exp(cnn.predict(cnn.fit(train, labels, classes, threads=threads), test))


def cross_validate(X, mels, y, folds, classes) -> tuple[dict, dict]:
    index = np.searchsorted(classes, y)
    svm = np.zeros((len(y), len(classes)))
    net = np.zeros_like(svm)
    parts = [folds == fold for fold in np.unique(folds)]
    use_gpu = torch_device().type != "cpu"
    if use_gpu:
        # Trên GPU, chạy tuần tự từng phần để tận dụng toàn bộ GPU và tránh tràn VRAM.
        for test in parts:
            svm[test] = svm_scores(fit_svm(X[~test], y[~test], folds[~test]).best_estimator_, X[test])
            net[test] = _run_cnn([m for m, t in zip(mels, test) if not t], index[~test],
                                 [m for m, t in zip(mels, test) if t], len(classes), threads=0)
            print("svm", (classes[svm[test].argmax(1)] == y[test]).mean(),
                  "cnn", (classes[net[test].argmax(1)] == y[test]).mean(), flush=True)
    else:
        # Trên CPU, mỗi phần một tiến trình, chia đều luồng CPU sẵn có.
        per_worker = max(1, num_threads() // len(parts))
        with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
            nets = [pool.submit(_run_cnn, [m for m, t in zip(mels, test) if not t], index[~test],
                                [m for m, t in zip(mels, test) if t], len(classes), per_worker)
                    for test in parts]
            for test, job in zip(parts, nets):
                svm[test] = svm_scores(fit_svm(X[~test], y[~test], folds[~test]).best_estimator_, X[test])
                net[test] = job.result()
                print("svm", (classes[svm[test].argmax(1)] == y[test]).mean(),
                      "cnn", (classes[net[test].argmax(1)] == y[test]).mean(), flush=True)

    # Mỗi phần dùng trọng số và ngưỡng dò từ các phần khác.
    mixed, rejected = np.zeros_like(svm), np.zeros(len(y), bool)
    for fold in np.unique(folds):
        test = folds == fold
        settings = choose(svm[~test], net[~test], y[~test], classes)
        mixed[test] = combine(svm[test], net[test], settings["cnn_weight"])
        rejected[test] = other_probability(mixed[test], classes) >= settings["other_threshold"]
    return ({"SVM": svm, "CNN": net, "SVM + CNN": mixed, "rejected": rejected},
            choose(svm, net, y, classes))


def report(scores: dict, y: np.ndarray, classes: np.ndarray) -> dict:
    listed = np.isin(y, list(NAMES))
    known = np.isin(classes, list(NAMES))
    group = np.vectorize(lambda label: GROUP_OF.get(label, OTHER))
    result = {"clips": len(y), "classes_in_dataset": len(classes), "classes_listed": len(NAMES)}
    for name in ("SVM", "CNN", "SVM + CNN"):
        best_all = classes[scores[name].argmax(1)]
        best = classes[known][scores[name][:, known].argmax(1)]
        result[name] = {
            "accuracy_all_classes": round(float((best_all == y).mean()), 4),
            "accuracy_listed": round(float((best == y)[listed].mean()), 4),
            "group_accuracy": round(float((group(best) == group(y))[listed].mean()), 4)}
    if not listed.all():
        result["other_detected"] = round(float(scores["rejected"][~listed].mean()), 4)
        result["listed_wrongly_rejected"] = round(float(scores["rejected"][listed].mean()), 4)
    result["recall"] = {NAMES[k]: round(float((best[y == k] == k).mean()), 3) for k in NAMES}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    from . import cnn

    X, mels, y, folds = load_dataset(args.dataset)
    classes = np.unique(y)
    scores, settings = cross_validate(X, mels, y, folds, classes)
    result = report(scores, y, classes)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (ROOT / "results" / "sound.json").write_text(text + "\n", encoding="utf-8")
    print(text)

    search = fit_svm(X, y, folds)
    settings["svm"] = {k.removeprefix("svc__"): v for k, v in search.best_params_.items()}
    MODEL.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL / "features.npz", X=X, y=y)
    cnn.export(cnn.fit(mels, np.searchsorted(classes, y), len(classes)), MODEL / "cnn.onnx")
    (MODEL / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
