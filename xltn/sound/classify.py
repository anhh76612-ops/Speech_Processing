"""Phân loại âm thanh động vật và âm thanh nhiễu.

    python -m xltn.sound.classify tieng_cho.wav
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from .. import audio
from ..config import MODELS
from .features import CLIP_FRAMES, RATE, extract, fit_length, log_mel
from .labels import ANIMALS, GROUP_OF, NAMES, OTHER

MODEL = MODELS / "sound"


def svm_pipeline(**parameters) -> Pipeline:
    return make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=200),
                         SVC(break_ties=True, **parameters))


def svm_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Đổi điểm một-chọi-tất-cả của SVM thành phân bố trên các lớp."""
    return softmax(model.decision_function(X))


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def combine(svm: np.ndarray, cnn: np.ndarray, cnn_weight: float) -> np.ndarray:
    """Trung bình nhân có trọng số của hai phân bố."""
    return softmax((1 - cnn_weight) * np.log(svm + 1e-9) + cnn_weight * np.log(cnn + 1e-9))


@lru_cache(maxsize=1)
def _load():
    """Học lại SVM từ đặc trưng đã lưu thay vì dùng pickle, nên chạy với mọi bản scikit-learn."""
    import onnxruntime
    settings = json.loads((MODEL / "settings.json").read_text())
    with np.load(MODEL / "features.npz", allow_pickle=False) as data:
        svm = svm_pipeline(**settings["svm"]).fit(data["X"], data["y"])
    network = onnxruntime.InferenceSession(str(MODEL / "cnn.onnx"),
                                           providers=["CPUExecutionProvider"])
    return settings, svm, network


def probabilities(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tên lớp, xác suất). Bản ghi dài được chia đoạn rồi lấy trung bình ở phần CNN."""
    settings, svm, network = _load()
    mel = log_mel(signal)
    starts = range(0, max(1, mel.shape[1] - CLIP_FRAMES // 2), CLIP_FRAMES)
    batch = np.stack([fit_length(mel, start) for start in starts])[:, None]
    logits = network.run(None, {"mel": batch})[0]
    scores = combine(svm_scores(svm, extract(signal)[None]),
                     softmax(logits).mean(axis=0, keepdims=True), settings["cnn_weight"])
    return svm.classes_, scores[0]


def classify(signal: np.ndarray, top: int = 3) -> dict:
    """`signal` là float mono ở tần số `RATE`. Các lớp xếp theo mức khớp giảm dần.

    `animal` là xác suất gộp của các lớp động vật.
    """
    classes, scores = probabilities(signal)
    known = np.isin(classes, list(NAMES))
    order = [i for i in np.argsort(scores)[::-1] if known[i]][:top]
    label = str(classes[order[0]])
    other = bool(scores[~known].sum() >= _load()[0]["other_threshold"])
    return {"group": OTHER if other else GROUP_OF[label],
            "label": OTHER if other else NAMES[label],
            "candidates": [NAMES[str(classes[i])] for i in order],
            "animal": float(sum(score for name, score in zip(classes, scores)
                                if GROUP_OF.get(str(name)) == ANIMALS))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    result = classify(audio.load(parser.parse_args().wav, RATE))
    print(f"Nhóm: {result['group']}\nLoại: {result['label']}")
    print("Các khả năng gần nhất:", ", ".join(result["candidates"]))
