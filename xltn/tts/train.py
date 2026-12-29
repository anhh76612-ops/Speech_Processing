"""Học giọng đọc từ các câu thu sẵn.

    pip install torch onnx
    python -m xltn.tts.train build/tts

Thư mục cần có `sentences.txt` (mỗi dòng một câu) và `wav/00000.wav`, `wav/00001.wav`...
HMM của phần nhận dạng căn thời gian âm vị, `lpc.analyze` đo tham số, mạng nơ-ron học
ánh xạ từ âm vị sang tham số.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .. import audio
from ..asr.align import Aligner
from ..asr.features import RATE as ASR_RATE
from ..asr.lexicon import pronounce
from ..config import CONFIG, ROOT
from ..runtime import torch_device
from . import lpc
from .voice import FEATURES, MODEL, SILENCE, STEP, _index, _place, encode, split_phone, to_features

SETTINGS = CONFIG["tts"]["train"]
_aligner: Aligner | None = None


def _measure(job: tuple[Path, str]):
    """(âm vị từng từ, số khung mỗi âm vị, đặc trưng từng khung), hoặc None nếu câu không khớp."""
    global _aligner
    _aligner = _aligner or Aligner()
    path, text = job
    signal, words = audio.load(path, lpc.RATE), text.split()
    try:
        aligned = _aligner.align(audio.resample(signal, lpc.RATE, ASR_RATE), words)
        features = to_features(lpc.analyze(signal))[::STEP]
    except ValueError:
        return None
    # Chỉ giữ lặng ở đầu và cuối; lặng ngắn giữa câu nhập vào âm vị đứng trước.
    names, seconds = [], []
    for phone in aligned:
        if phone.name == SILENCE and names:
            seconds[-1] += phone.seconds
        else:
            names.append(phone.name)
            seconds.append(phone.seconds)
    if names[0] != SILENCE:
        names.insert(0, SILENCE)
        seconds.insert(0, 0.0)
    if aligned[-1].name == SILENCE and len(names) > 1:
        seconds[-1] -= aligned[-1].seconds
        seconds.append(aligned[-1].seconds)
    else:
        seconds.append(0.0)
    names.append(SILENCE)
    phones = [pronounce(word) for word in words]
    if names[1:-1] != [p for word in phones for p in word]:
        return None
    ends = np.round(np.cumsum(seconds) * lpc.RATE / lpc.HOP / STEP).astype(int)
    ends[-1] = len(features)
    counts = np.maximum(np.diff(np.append(0, ends)), 1)
    counts[-1] = max(1, len(features) - counts[:-1].sum())
    if counts.sum() != len(features):
        return None
    return phones, counts, features.astype(np.float32)


class Convolution(nn.Module):
    """Tích chập từng kênh theo thời gian, rồi mạng hai lớp trộn các kênh; có đường tắt."""

    def __init__(self, width: int, kernel: int):
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width), nn.Dropout(SETTINGS["dropout"]))

    def forward(self, x):
        return x + self.mix(self.conv(x.transpose(1, 2)).transpose(1, 2))


class Encoder(nn.Module):
    """Nhìn cả câu để biết ngữ cảnh của từng âm vị."""

    def __init__(self, symbols: int):
        super().__init__()
        width = SETTINGS["width"]
        self.symbol, self.tone = nn.Embedding(symbols, width), nn.Embedding(7, width)
        self.position = nn.Embedding(6, width)
        self.layers = nn.Sequential(*(Convolution(width, 5)
                                      for _ in range(SETTINGS["encoder_layers"])))
        self.recurrent = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)

    def forward(self, phones):
        x = self.symbol(phones[..., 0]) + self.tone(phones[..., 1]) + self.position(phones[..., 2])
        x = self.layers(x)
        return x + self.recurrent(x)[0]


class Durations(nn.Module):
    def __init__(self, symbols: int):
        super().__init__()
        self.encoder = Encoder(symbols)
        self.out = nn.Linear(SETTINGS["width"], 1)

    def forward(self, phones):
        return self.out(self.encoder(phones))[..., 0]


class FrameDecoder(nn.Module):
    def __init__(self, symbols: int):
        super().__init__()
        width = SETTINGS["width"]
        self.encoder = Encoder(symbols)
        self.place = nn.Linear(2, width)
        self.layers = nn.Sequential(*(Convolution(width, 9)
                                      for _ in range(SETTINGS["decoder_layers"])))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, FEATURES))

    def forward(self, phones, index, place):
        x = self.encoder(phones)
        x = torch.gather(x, 1, index[..., None].expand(-1, -1, x.shape[-1]))
        return self.out(self.layers(x + self.place(place)))


def _batch(items: list, chosen, device=None) -> tuple:
    def pad(position, value=0.0):
        tensor = pad_sequence([torch.as_tensor(items[i][position]) for i in chosen],
                              batch_first=True, padding_value=value)
        return tensor.to(device) if device is not None else tensor
    return pad(0), pad(1), pad(2), pad(3), pad(4)


def _losses(durations, decoder, batch) -> tuple[torch.Tensor, torch.Tensor]:
    phones, seconds, index, place, target = batch
    real = seconds > 0
    duration = F.l1_loss(durations(phones)[real], torch.log(seconds[real]))
    frames = place[..., 1] > 0
    output = decoder(phones, index, place)
    delta = F.l1_loss((output[:, 1:] - output[:, :-1])[frames[:, 1:]],
                      (target[:, 1:] - target[:, :-1])[frames[:, 1:]])
    return duration, F.l1_loss(output[frames], target[frames]) + delta


def train(items: list, symbols: int, held_out: int) -> tuple[Durations, FrameDecoder, dict]:
    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    device = torch_device()
    durations, decoder = Durations(symbols).to(device), FrameDecoder(symbols).to(device)
    parameters = [*durations.parameters(), *decoder.parameters()]
    used = np.arange(len(items) - held_out)
    size = SETTINGS["batch"]
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, SETTINGS["learning_rate"], total_steps=SETTINGS["epochs"] * (len(used) // size))
    check = _batch(items, range(len(items) - held_out, len(items)), device)
    history = {}
    for epoch in range(SETTINGS["epochs"]):
        order = rng.permutation(used)
        for start in range(0, len(order) - size + 1, size):
            loss = sum(_losses(durations, decoder, _batch(items, order[start:start + size], device)))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
        if epoch % 5 == 4 or epoch == SETTINGS["epochs"] - 1:
            for model in (durations, decoder):
                model.eval()
            with torch.no_grad():
                history = dict(zip(("held_out_log_duration_error", "held_out_frame_error"),
                                   (round(float(x), 4) for x in _losses(durations, decoder, check))))
            print(epoch + 1, history, flush=True)
            for model in (durations, decoder):
                model.train()
    return durations.cpu().eval(), decoder.cpu().eval(), history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    texts = (args.data / "sentences.txt").read_text(encoding="utf-8").splitlines()
    jobs = [(args.data / "wav" / f"{i:05d}.wav", text) for i, text in enumerate(texts)]
    with ProcessPoolExecutor() as pool:
        measured = [m for m in pool.map(_measure, jobs, chunksize=16) if m]
    print(f"Dùng được {len(measured)}/{len(jobs)} câu", flush=True)

    every = np.concatenate([m[2] for m in measured])
    mean, std = every.mean(0), every.std(0) + 1e-6
    # Từ điển ký hiệu lấy từ mọi âm vị có thể có, để câu mới không gặp ký hiệu lạ.
    phones = (Path(MODEL.parent) / "asr" / "vi.dic").read_text(encoding="utf-8").splitlines()
    symbols = [SILENCE, *sorted({split_phone(p)[0] for line in phones for p in line.split()[1:]})]
    hop = STEP * lpc.HOP / lpc.RATE
    items = [(encode(words, symbols), (counts * hop).astype(np.float32), _index(counts),
              _place(counts), (features - mean) / std) for words, counts, features in measured]
    durations, decoder, quality = train(items, len(symbols), SETTINGS["held_out"])

    MODEL.mkdir(parents=True, exist_ok=True)
    phones = torch.as_tensor(items[0][0])[None]
    axes = {"phones": {1: "phones"}, "index": {1: "frames"}, "place": {1: "frames"}}
    torch.onnx.export(durations, (phones,), str(MODEL / "durations.onnx"), dynamo=False,
                      input_names=["phones"], output_names=["seconds"],
                      dynamic_axes={"phones": axes["phones"], "seconds": {1: "phones"}})
    torch.onnx.export(
        decoder, (phones, torch.as_tensor(items[0][2])[None], torch.as_tensor(items[0][3])[None]),
        str(MODEL / "frames.onnx"), dynamo=False, input_names=["phones", "index", "place"],
        output_names=["features"], dynamic_axes=axes | {"features": {1: "frames"}})
    (MODEL / "voice.json").write_text(json.dumps(
        {"symbols": symbols, "mean": mean.tolist(), "std": std.tolist()}), encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "voice.json").write_text(json.dumps(
        {"sentences": len(measured), **quality}, indent=2) + "\n")
