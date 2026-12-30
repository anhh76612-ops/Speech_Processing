"""Nhận dạng câu nói tiếng Việt tự do bằng mạng nơ-ron Zipformer đã huấn luyện sẵn.

    python -m xltn.asr.speech ghi_am.wav

Mô hình này do người khác huấn luyện, dùng để đối chiếu với HMM của đồ án (`recognize.py`).
"""
from __future__ import annotations

import argparse
import re
import threading
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import sherpa_onnx

from .. import audio
from ..config import CONFIG
from ..pretrained import path_of
from ..runtime import create_sherpa

RATE = 16000


@lru_cache(maxsize=2)
def _model(live: bool) -> sherpa_onnx.OfflineRecognizer:
    folder = path_of("asr")
    return create_sherpa(lambda provider, threads: sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
        num_threads=threads, provider=provider))


def _decode(signal: np.ndarray, live: bool = False) -> tuple[str, np.ndarray]:
    """(câu nghe được, thời điểm của từng mảnh từ tính bằng giây)."""
    if len(signal) < RATE // 5:
        return "", np.empty(0)
    signal = audio.denoise(signal, RATE)
    # Câu ngắn nhận tốt hơn khi có khoảng lặng hai đầu.
    padding = RATE // 4 if live else RATE // 2
    signal = np.pad(signal, padding)
    model = _model(live)
    stream = model.create_stream()
    stream.accept_waveform(RATE, signal.astype(np.float32))
    model.decode_stream(stream)
    text = re.sub(r"\s+", " ", stream.result.text).strip().lower()
    return text, np.array(stream.result.timestamps) - padding / RATE


def transcribe(signal: np.ndarray) -> str:
    """`signal` là float mono 16 kHz. Trả về chữ thường, không dấu câu."""
    return _decode(signal)[0]


# Tách mô hình trực tiếp để bản ghi trước đang phân loại không chặn micro.
_live_lock = threading.Lock()


def warm_live() -> None:
    with _live_lock:
        _model(True)


def _frame_rms(signal: np.ndarray) -> np.ndarray:
    frame = RATE // 50  # 20 ms
    count = len(signal) // frame
    if count == 0:
        return np.array([float(np.sqrt(np.mean(signal ** 2)))]) if len(signal) else np.empty(0)
    frames = signal[:count * frame].reshape(count, frame)
    return np.sqrt((frames ** 2).mean(axis=1))


def _has_speech(signal: np.ndarray, noise_floor: float | None = None) -> bool:
    """Kiểm tra đoạn âm thanh có giọng nói gần micro hay chỉ là tạp âm/tiếng ồn bên ngoài."""
    if not len(signal):
        return False
    web = CONFIG["web"]
    min_peak = float(web.get("live_min_peak", 0.05))
    min_rms = float(web.get("live_min_rms", 0.025))
    snr_ratio = float(web.get("live_snr_ratio", 2.5))
    threshold = max(min_rms, (noise_floor or 0.0) * snr_ratio)
    if float(np.max(np.abs(signal))) < max(min_peak, threshold * 1.5):
        return False
    rms = _frame_rms(signal)
    if len(rms) < 3:
        return bool((rms >= threshold).all())
    active = rms >= threshold
    # Cần ít nhất 3 khung 20 ms liên tiếp (60 ms) để bỏ qua xung nhiễu và tiếng ồn ngắn bên ngoài.
    return bool((active[:-2] & active[1:-1] & active[2:]).any())


class LiveTranscript:
    def __init__(self) -> None:
        self.pending = np.empty(0, dtype=np.float32)
        self.committed = self.text = ""
        self.noise_floor: float | None = None

    def _update_noise_floor(self, samples: np.ndarray) -> None:
        rms = _frame_rms(samples)
        if not len(rms):
            return
        level = min(float(np.median(rms)), 0.06)
        self.noise_floor = level if self.noise_floor is None else 0.85 * self.noise_floor + 0.15 * level

    def update(self, samples: np.ndarray, final: bool = False) -> str:
        silent = not _has_speech(samples, self.noise_floor)
        if silent:
            self._update_noise_floor(samples)
            if not len(self.pending):
                return self.text
            self.pending = np.concatenate((self.pending, samples))
            if not _has_speech(self.pending[-RATE // 4:], self.noise_floor):
                self.committed = self.text
                self.pending = self.pending[:0]
            return self.text
        self.pending = np.concatenate((self.pending, samples))
        frame = RATE // 50
        limit = (4 if final else 3) * RATE
        while len(self.pending) >= limit:
            # Khi nói liên tục, tách ở khoảng 60 ms nhỏ tiếng nhất gần cuối.
            levels = (self.pending[:3 * RATE].reshape(-1, frame) ** 2).mean(axis=1)
            energy = np.convolve(levels[90:], np.ones(3), "valid")
            cut = (91 + int(energy.argmin())) * frame
            self.committed = self._read(self.pending[:cut])
            self.pending = self.pending[cut:]
        self.text = self._read(self.pending)
        return self.text

    def _read(self, signal: np.ndarray) -> str:
        if not _has_speech(signal, self.noise_floor):
            return self.committed
        with _live_lock:
            text, _ = _decode(signal, live=True)
        return f"{self.committed} {text}".strip()


class Heard(NamedTuple):
    words: int           # số từ khác nhau; tiếng động vật thường chỉ ra một từ lặp lại
    loud: np.ndarray     # từng khung 10 ms có tiếng động không
    spoken: np.ndarray   # khung đó có nằm sát một từ nghe được không

    text: str = ""

    @property
    def share(self) -> float:
        """Tỷ lệ thời gian có tiếng động mà tiếng động đó là lời nói, từ 0 đến 1."""
        return float((self.loud & self.spoken).sum() / max(1, self.loud.sum()))


def listen(signal: np.ndarray) -> Heard:
    text, times = _decode(signal)
    settings = CONFIG["speech_detector"]
    hop = RATE // 100
    frames = signal[:len(signal) // hop * hop].reshape(-1, hop)
    level = np.sqrt((frames ** 2).mean(axis=1))
    loud = level > level.max(initial=0) * 10 ** (-settings["quiet_db"] / 20)
    centers = (np.arange(len(frames)) + 0.5) / 100
    spoken = (np.abs(centers[:, None] - times) < settings["word_reach_seconds"]).any(axis=1)
    return Heard(len(set(re.findall(r"\w+", text))), loud, spoken, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    print(transcribe(audio.load(parser.parse_args().wav, RATE)) or "(không nghe ra câu nào)")
