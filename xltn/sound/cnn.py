"""Mạng CNN nhỏ học từ đầu trên phổ log-mel. Chỉ cần PyTorch khi huấn luyện."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import CONFIG
from ..runtime import torch_device
from .features import CLIP_FRAMES, SETTINGS as FEATURES, fit_length

SETTINGS = CONFIG["sound"]["cnn"]


class Block(nn.Module):
    """Tích chập tách kênh hai lần, có đường tắt."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, groups=outputs, bias=False),
            nn.Conv2d(outputs, outputs, 1, bias=False), nn.BatchNorm2d(outputs))
        self.skip = nn.Conv2d(inputs, outputs, 1, bias=False)

    def forward(self, x):
        return F.max_pool2d(F.relu(self.body(x) + self.skip(x)), 2)


class SoundNet(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        channels = [16, *SETTINGS["channels"]]
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(16), nn.ReLU())
        self.blocks = nn.Sequential(*(Block(a, b) for a, b in zip(channels, channels[1:])))
        self.head = nn.Sequential(nn.Dropout(SETTINGS["dropout"]),
                                  nn.Linear(channels[-1] * 2, classes))

    def forward(self, x):
        x = self.blocks(self.stem(x)).mean(dim=2)  # gộp theo tần số
        return self.head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))


def _augment(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dịch vòng theo thời gian, dịch nhẹ theo tần số và che ngẫu nhiên vài dải."""
    out = fit_length(mel, int(rng.integers(mel.shape[1])))
    shift = int(rng.integers(-3, 4))
    out = np.roll(out, shift, axis=0)
    if shift > 0:
        out[:shift] = out[shift]
    elif shift < 0:
        out[shift:] = out[shift - 1]
    for _ in range(2):
        width, at = int(rng.integers(0, 10)), int(rng.integers(0, len(out) - 10))
        out[at:at + width] = 0
        width, at = int(rng.integers(0, 30)), int(rng.integers(0, CLIP_FRAMES - 30))
        out[:, at:at + width] = 0
    return out


def fit(mels: list[np.ndarray], labels: np.ndarray, classes: int,
        threads: int | None = None) -> SoundNet:
    """Số vòng lặp cố định trước, không nhìn vào tập kiểm tra để dừng."""
    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    device = torch_device(threads)
    model = SoundNet(classes).to(device=device, memory_format=torch.channels_last)
    steps = SETTINGS["epochs"] * (len(mels) // SETTINGS["batch"])
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, SETTINGS["learning_rate"], total_steps=steps)
    targets = F.one_hot(torch.tensor(labels, device=device), classes).float()
    for _ in range(SETTINGS["epochs"]):
        order = rng.permutation(len(mels))
        for start in range(0, len(mels) - SETTINGS["batch"] + 1, SETTINGS["batch"]):
            chosen = order[start:start + SETTINGS["batch"]]
            x = torch.tensor(np.stack([_augment(mels[i], rng) for i in chosen]),
                             device=device)[:, None]
            y = targets[chosen]
            mix = float(rng.beta(SETTINGS["mixup"], SETTINGS["mixup"]))
            other = torch.randperm(len(chosen), device=device)
            x, y = mix * x + (1 - mix) * x[other], mix * y + (1 - mix) * y[other]
            loss = F.cross_entropy(model(x.contiguous(memory_format=torch.channels_last)), y,
                                   label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict(model: SoundNet, mels: list[np.ndarray]) -> np.ndarray:
    """Log xác suất của từng đoạn."""
    device = next(model.parameters()).device
    x = torch.tensor(np.stack([fit_length(mel) for mel in mels]))[:, None]
    return torch.cat([F.log_softmax(model(part.to(device)), 1).cpu()
                      for part in x.split(64)]).numpy()


def export(model: SoundNet, path) -> None:
    example = torch.zeros(1, 1, FEATURES["mel_filters"], CLIP_FRAMES)
    torch.onnx.export(model.cpu(), example, str(path), input_names=["mel"], output_names=["logits"],
                      dynamic_axes={"mel": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
