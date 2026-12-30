"""Phát hiện các sự kiện độc lập trên trục thời gian gốc."""
import csv
from functools import lru_cache
from typing import TypedDict

import numpy as np

from ..pretrained import yamnet_path
from ..runtime import onnx_session

RATE = 16000
HOP = 0.48
WINDOW = 0.96
# Ngưỡng thử nghiệm, cần hiệu chỉnh trên bản ghi hỗn hợp thực tế.
DETECT = 0.30
SUGGEST = 0.15
OTHER_DETECT = 0.60
GROUPS = {
    "speech": ("Giọng nói", (0, 1, 5)),
    "dog": ("Tiếng chó", range(69, 76)),
    "bird": ("Tiếng chim", range(106, 116)),
    "breathing": ("Hơi thở", (36,)),
    "wheeze": ("Tiếng thở rít", (37,)),
    "cough": ("Tiếng ho", (42,)),
}
GROUPED = {i for _, indices in GROUPS.values() for i in indices}


class Event(TypedDict):
    key: str
    label: str
    start: float
    end: float
    score: float


@lru_cache(maxsize=1)
def _load():
    folder = yamnet_path()
    with (folder / "yamnet_class_map.csv").open(encoding="utf-8", newline="") as source:
        labels = [row["display_name"] for row in csv.DictReader(source)]
    return onnx_session(folder / "yamnet.onnx"), labels


def scores(signal: np.ndarray) -> np.ndarray:
    session, _ = _load()
    return session.run(["output_0"], {"waveform": signal.astype(np.float32)})[0]


def detect(signal: np.ndarray) -> tuple[list[Event], list[str]]:
    frames = scores(signal)
    duration = len(signal) / RATE
    events: list[Event] = []
    suggestions = []

    def collect(key: str, label: str, values: np.ndarray) -> None:
        last = None
        for index in np.flatnonzero(values >= DETECT):
            start = round(int(index) * HOP, 2)
            if start >= duration:
                break
            end = min(duration, round(start + WINDOW, 2))
            score = round(float(values[index]), 4)
            if last is not None and start <= last["end"]:
                last["end"] = end
                last["score"] = max(last["score"], score)
            else:
                last = Event(key=key, label=label, start=start, end=end, score=score)
                events.append(last)

    for key, (label, indices) in GROUPS.items():
        values = frames[:, indices].max(axis=1)
        collect(key, label, values)
        if key == "bird" and SUGGEST <= values.max() < DETECT:
            suggestions.append("bird")
    if any(e["key"] in {"cough", "breathing", "wheeze"} for e in events):
        suggestions.append("respiratory")
    # Nhãn chung thường lặp lại cùng một tiếng chó hoặc chim.
    for index in np.flatnonzero(frames.max(axis=0) >= OTHER_DETECT):
        if index in GROUPED or index == 494:  # Silence
            continue
        _, labels = _load()
        values = frames[:, index].copy()
        if index in (67, 68, 103):  # Animal, Domestic animals, Wild animals
            values[frames[:, [*range(69, 76), *range(106, 116)]].max(axis=1) >= DETECT] = 0
        collect(f"yamnet-{index}", labels[index], np.where(values >= OTHER_DETECT, values, 0))
    return sorted(events, key=lambda e: e["start"]), suggestions
