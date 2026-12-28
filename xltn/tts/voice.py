"""Mô hình giọng đọc: chuỗi âm vị -> thời lượng, F0, độ hữu thanh, độ lợi và LSF của từng khung.

Mạng chỉ dự đoán tham số. Âm thanh do `lpc.synthesize` tạo ra từ các tham số đó.
Đầu vào và đầu ra được mô tả ở đây để phần huấn luyện và phần đọc dùng chung.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from ..asr.lexicon import pronounce
from ..config import CONFIG, MODELS
from . import lpc, lsf

MODEL = MODELS / "tts"
SILENCE = "SIL"
STEP = 2                                  # mạng dự đoán mỗi 10 ms, rồi nội suy về 5 ms
FEATURES = lpc.ORDER + 1 + lpc.BANDS + 1  # LSF, log G, độ hữu thanh theo dải, log2 F0
_GAIN, _VOICING, _PITCH = lpc.ORDER, slice(lpc.ORDER + 1, -1), -1


def split_phone(phone: str) -> tuple[str, int]:
    """Tách thanh điệu khỏi nguyên âm: "A5" -> ("A", 5). Phụ âm có thanh 0."""
    return (phone[:-1], int(phone[-1])) if phone[-1].isdigit() else (phone, 0)


def encode(words: list[list[str]], symbols: list[str]) -> np.ndarray:
    """Mỗi âm vị một hàng: (ký hiệu, thanh của âm tiết, vị trí trong âm tiết). Có lặng hai đầu."""
    rows = [(symbols.index(SILENCE), 0, 0)]
    for phones in words:
        parts = [split_phone(p) for p in phones]
        tone = max(t for _, t in parts)
        for position, (name, _) in enumerate(parts):
            rows.append((symbols.index(name), tone, min(position + 1, 5)))
    rows.append((symbols.index(SILENCE), 0, 0))
    return np.array(rows, dtype=np.int64)


def to_features(frames: lpc.Frames) -> np.ndarray:
    """Đổi tham số LPC sang dạng mượt, lấy trung bình được. F0 nối thẳng qua đoạn vô thanh."""
    voiced = np.flatnonzero(frames.f0 > 0)
    if not len(voiced):
        raise ValueError("Bản ghi không có đoạn hữu thanh nào")
    log_f0 = np.interp(np.arange(len(frames)), voiced, np.log2(frames.f0[voiced]))
    # Bỏ cực giải nhấn (chia đa thức cho 1 - 0.97 z^-1) để còn đúng ORDER hệ số.
    pure = np.zeros((len(frames), lpc.ORDER + 1))
    carry = np.zeros(len(frames))
    for k in range(lpc.ORDER + 1):
        carry = frames.lpc[:, k] + lpc.PRE_EMPHASIS * carry
        pure[:, k] = carry
    return np.column_stack([lsf.from_lpc(pure), np.log(frames.gain + 1e-6),
                            frames.voicing, log_f0])


def to_frames(features: np.ndarray) -> lpc.Frames:
    """Ngược lại của `to_features`, có thêm các ràng buộc để bộ lọc luôn ổn định."""
    spectrum = lsf.stabilize(lsf.sharpen(lsf.stabilize(features[:, :lpc.ORDER]),
                                         CONFIG["tts"]["sharpen"]))
    pure = lsf.to_lpc(spectrum)
    full = np.pad(pure, ((0, 0), (0, 1)))
    full[:, 1:] -= lpc.PRE_EMPHASIS * pure
    voicing = np.clip(features[:, _VOICING], 0, 1)
    voiced = voicing[:, 0] >= lpc.VOICING_THRESHOLD
    f0 = np.where(voiced, 2 ** features[:, _PITCH], 0.0)
    return lpc.Frames(f0, voicing * voiced[:, None], np.exp(features[:, _GAIN]), full)


def resample_features(features: np.ndarray, count: int) -> np.ndarray:
    grid = np.linspace(0, len(features) - 1, count)
    low = np.floor(grid).astype(int)
    high = np.minimum(low + 1, len(features) - 1)
    part = (grid - low)[:, None]
    return (1 - part) * features[low] + part * features[high]


@lru_cache(maxsize=1)
def _load():
    import onnxruntime
    options = dict(providers=["CPUExecutionProvider"])
    meta = json.loads((MODEL / "voice.json").read_text(encoding="utf-8"))
    return (meta, onnxruntime.InferenceSession(str(MODEL / "durations.onnx"), **options),
            onnxruntime.InferenceSession(str(MODEL / "frames.onnx"), **options))


def speak(words: list[str], speed: float = 1.0, pitch: float = 1.0) -> lpc.Frames:
    """Tham số LPC của một cụm từ đọc liền hơi."""
    meta, durations, decoder = _load()
    phones = encode([pronounce(word) for word in words], meta["symbols"])
    seconds = np.exp(durations.run(None, {"phones": phones[None]})[0][0])
    hop = STEP * lpc.HOP / lpc.RATE
    # Làm tròn theo tổng dồn để sai số không tích luỹ; mỗi âm vị có ít nhất một khung.
    ends = np.round(np.cumsum(seconds) / speed / hop).astype(int)
    counts = np.maximum(np.diff(np.append(0, ends)), 1)
    features = decoder.run(None, {"phones": phones[None], "index": _index(counts)[None],
                                  "place": _place(counts)[None]})[0][0]
    features = features * np.array(meta["std"]) + np.array(meta["mean"])
    frames = to_frames(resample_features(features, len(features) * STEP))
    frames.f0 = frames.f0 * pitch
    return frames


def _index(counts: np.ndarray) -> np.ndarray:
    """Mỗi khung thuộc âm vị nào."""
    return np.repeat(np.arange(len(counts)), counts).astype(np.int64)


def _place(counts: np.ndarray) -> np.ndarray:
    """Vị trí của khung trong âm vị (0..1) và thời lượng âm vị (giây)."""
    inside = np.concatenate([(np.arange(n) + 0.5) / n for n in counts])
    length = np.repeat(counts, counts) * STEP * lpc.HOP / lpc.RATE
    return np.column_stack([inside, length]).astype(np.float32)
