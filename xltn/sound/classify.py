"""Phân loại âm thanh động vật và âm thanh nhiễu.

    python -m xltn.sound.classify tieng_cho.wav
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from .. import audio
from .features import RATE, extract
from .labels import GROUPS, NAMES, group_of

MODEL = Path(__file__).resolve().parents[2] / "models" / "sound" / "features.npz"


def build_model() -> Pipeline:
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", n_quantiles=200),
        SVC(C=5, gamma=0.0015, break_ties=True))


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    """Học lại SVM từ đặc trưng đã lưu (dưới một giây).

    Không lưu mô hình bằng pickle nên chạy được với nhiều phiên bản scikit-learn.
    """
    with np.load(MODEL, allow_pickle=False) as data:
        return build_model().fit(data["X"], data["y"])


def classify(signal: np.ndarray, top: int = 3) -> dict:
    """`signal` là float mono ở tần số `RATE`. Các lớp xếp theo mức khớp giảm dần."""
    model = load_model()
    scores = model.decision_function(extract(signal)[None])[0]
    order = np.argsort(scores)[::-1][:top]
    labels = [str(model.classes_[i]) for i in order]
    return {
        "group": GROUPS[group_of(labels[0])],
        "label": NAMES[labels[0]],
        "candidates": [NAMES[label] for label in labels],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    result = classify(audio.load(parser.parse_args().wav, RATE))
    print(f"Nhóm: {result['group']}\nLoại: {result['label']}")
    print("Các khả năng gần nhất:", ", ".join(result["candidates"]))
