"""Sàng lọc dấu hiệu bất thường hô hấp (ho, ran nổ, ran rít) từ âm thanh 16 kHz.

    python -m xltn.sound.respiratory predict am_phoi.wav
    python -m xltn.sound.respiratory train data/ICBHI_2017

Lưu ý y tế: kết quả chỉ mang tính sàng lọc tham khảo, không thay thế chẩn đoán của bác sĩ.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .. import audio
from ..config import CONFIG, MODELS, ROOT
from ..pretrained import ModelUnavailable
from ..runtime import onnx_session, torch_device

SETTINGS = CONFIG["sound"]["respiratory"]
MODEL = MODELS / "respiratory"
RATE, FFT, HOP = SETTINGS["rate"], SETTINGS["fft"], SETTINGS["hop"]
CLIP_FRAMES = round(SETTINGS["clip_seconds"] * RATE / HOP)
HOP_FRAMES = max(1, round(SETTINGS["hop_seconds"] * RATE / HOP))

DISCLAIMER = "Kết quả chỉ mang tính sàng lọc tham khảo, không thay thế chẩn đoán y tế."
DEFAULT_LABELS = {
    "normal": "Bình thường",
    "crackle": "Có dấu hiệu ran nổ",
    "wheeze": "Có dấu hiệu ran rít",
    "both": "Có dấu hiệu cả ran nổ và ran rít",
}


@lru_cache(maxsize=1)
def _filters() -> np.ndarray:
    return audio.mel_filters(RATE, FFT, SETTINGS["mel_filters"],
                             SETTINGS["low_hz"], SETTINGS["high_hz"])


def bandpass(signal: np.ndarray) -> np.ndarray:
    """Lọc thông dải 100–4000 Hz để bỏ ù trầm tim/ma sát và nhiễu cao tần."""
    x = np.asarray(signal, dtype=np.float64)
    if len(x) <= 15:
        return x
    low = SETTINGS["low_hz"] / (RATE / 2)
    high = min(0.99, SETTINGS["high_hz"] / (RATE / 2))
    sos = butter(4, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


def log_mel(signal: np.ndarray) -> np.ndarray:
    """Phổ log-mel (mel_filters, frames) float32 dùng chung cho cả huấn luyện và suy luận."""
    if len(signal) < RATE // 5:
        raise ValueError("Đoạn âm thanh quá ngắn (cần ít nhất 0,2 giây)")
    filtered = bandpass(signal)
    peak = float(np.abs(filtered).max())
    if peak < 1e-5:
        raise ValueError("Đoạn âm thanh im lặng")
    normed = np.pad(filtered / peak, (0, max(0, FFT + 4 * HOP - len(filtered))))
    frames = np.lib.stride_tricks.sliding_window_view(normed, FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)) ** 2
    mel = np.log(power @ _filters().T + 1e-6)
    return ((mel - mel.mean()) / (mel.std() + 1e-6)).T.astype(np.float32)


def _fit_window(mel: np.ndarray, start: int = 0) -> np.ndarray:
    return np.take(mel, np.arange(start, start + CLIP_FRAMES) % mel.shape[1], axis=1)


def _windows(mel: np.ndarray) -> tuple[np.ndarray, list[float]]:
    starts = list(range(0, max(1, mel.shape[1] - CLIP_FRAMES + 1), HOP_FRAMES))
    if mel.shape[1] > CLIP_FRAMES and starts[-1] + CLIP_FRAMES < mel.shape[1]:
        starts.append(mel.shape[1] - CLIP_FRAMES)
    batch = np.stack([_fit_window(mel, s) for s in starts])[:, None]
    times = [round(s * HOP / RATE, 2) for s in starts]
    return batch.astype(np.float32), times


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - x.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


@lru_cache(maxsize=1)
def _load():
    model_path = MODEL / "model.onnx"
    labels_path = MODEL / "labels.json"
    if not model_path.is_file() or not labels_path.is_file():
        raise ModelUnavailable(
            "Chưa có mô hình sàng lọc hô hấp (models/respiratory/model.onnx). "
            "Hãy huấn luyện bằng `python -m xltn.sound.respiratory train <thu_muc_du_lieu>`."
        )
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    return meta, onnx_session(model_path)


def classify(signal: np.ndarray) -> dict:
    """Phân tích tín hiệu 16 kHz bằng max-pooling qua các cửa sổ trượt."""
    meta, session = _load()
    classes: list[str] = meta["classes"]
    names: dict[str, str] = meta.get("names", DEFAULT_LABELS)
    batch, times = _windows(log_mel(signal))
    probs = _softmax(session.run(None, {"mel": batch})[0])

    # Max-pooling theo cửa sổ để không bị loãng xác suất khi tiếng ho/ran chỉ xuất hiện cục bộ.
    pooled = probs.max(axis=0)
    pooled = pooled / (pooled.sum() + 1e-9)
    order = np.argsort(pooled)[::-1]
    best_idx = int(order[0])
    best_key = classes[best_idx]
    best_window = int(np.argmax(probs[:, best_idx]))
    score = float(pooled[best_idx])

    return {
        "key": best_key,
        "label": names.get(best_key, best_key),
        "score": round(score, 4),
        "sure": score >= SETTINGS["sure_above"],
        "peak_seconds": times[best_window],
        "probabilities": {classes[i]: round(float(pooled[i]), 4) for i in order},
        "disclaimer": DISCLAIMER,
    }


def _load_icbhi(root: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[str]]:
    """Đọc tập ICBHI 2017: mỗi tệp .wav đi kèm .txt (start end crackle wheeze)."""
    classes = ["normal", "crackle", "wheeze", "both"]
    mels, labels, groups = [], [], []
    for wav in sorted(root.rglob("*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.is_file():
            continue
        patient = wav.stem.split("_")[0]
        signal = audio.load(wav, RATE)
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            start, end = int(float(parts[0]) * RATE), int(float(parts[1]) * RATE)
            crackle, wheeze = int(parts[2]), int(parts[3])
            segment = signal[max(0, start):min(len(signal), end)]
            if len(segment) < RATE // 5:
                continue
            try:
                mels.append(log_mel(segment))
            except ValueError:
                continue
            label = 3 if (crackle and wheeze) else 1 if crackle else 2 if wheeze else 0
            labels.append(label)
            groups.append(patient)
    return mels, np.array(labels, dtype=np.int64), np.array(groups), classes


def _load_folders(root: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[str]]:
    """Đọc tập dạng thư mục con theo lớp (ví dụ COUGHVID đã lọc nhãn chuyên gia)."""
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    classes = [d.name for d in dirs]
    mels, labels, groups = [], [], []
    for idx, folder in enumerate(dirs):
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".wav", ".flac", ".ogg", ".mp3", ".webm"}:
                continue
            try:
                mels.append(log_mel(audio.load(path, RATE)))
            except (ValueError, audio.UnreadableAudio):
                continue
            labels.append(idx)
            groups.append(path.stem.split("_")[0])
    return mels, np.array(labels, dtype=np.int64), np.array(groups), classes


def _build_net(num_classes: int):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self, inp: int, out: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(inp, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(),
                nn.Conv2d(out, out, 3, padding=1, groups=out, bias=False),
                nn.Conv2d(out, out, 1, bias=False), nn.BatchNorm2d(out),
            )
            self.skip = nn.Conv2d(inp, out, 1, bias=False)

        def forward(self, x):
            return F.max_pool2d(F.relu(self.body(x) + self.skip(x)), 2)

    class RespiratoryNet(nn.Module):
        def __init__(self):
            super().__init__()
            channels = [16, *SETTINGS["channels"]]
            self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
                                      nn.BatchNorm2d(16), nn.ReLU())
            self.blocks = nn.Sequential(*(Block(a, b) for a, b in zip(channels, channels[1:])))
            self.head = nn.Sequential(nn.Dropout(SETTINGS["dropout"]),
                                      nn.Linear(channels[-1] * 2, num_classes))

        def forward(self, x):
            x = self.blocks(self.stem(x)).mean(dim=2)
            return self.head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))

    return RespiratoryNet()


def _augment(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = _fit_window(mel, int(rng.integers(max(1, mel.shape[1]))))
    for _ in range(2):
        w, at = int(rng.integers(0, 8)), int(rng.integers(0, max(1, out.shape[0] - 8)))
        out[at:at + w] = 0
        w, at = int(rng.integers(0, 24)), int(rng.integers(0, max(1, CLIP_FRAMES - 24)))
        out[:, at:at + w] = 0
    return out


def _fit_model(mels: list[np.ndarray], labels: np.ndarray, num_classes: int):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    device = torch_device()
    model = _build_net(num_classes).to(device)

    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / (num_classes * np.maximum(counts, 1.0)), device=device)

    batch_size = min(SETTINGS["batch"], max(4, len(mels)))
    steps = max(1, SETTINGS["epochs"] * max(1, len(mels) // batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, SETTINGS["learning_rate"], total_steps=steps)
    targets = F.one_hot(torch.tensor(labels, device=device), num_classes).float()

    for _ in range(SETTINGS["epochs"]):
        order = rng.permutation(len(mels))
        for start in range(0, len(mels) - batch_size + 1, batch_size):
            chosen = order[start:start + batch_size]
            x = torch.tensor(np.stack([_augment(mels[i], rng) for i in chosen]),
                             device=device)[:, None]
            y = targets[chosen]
            mix = float(rng.beta(SETTINGS["mixup"], SETTINGS["mixup"]))
            other = torch.randperm(len(chosen), device=device)
            x, y = mix * x + (1 - mix) * x[other], mix * y + (1 - mix) * y[other]
            log_p = F.log_softmax(model(x), dim=1)
            loss = -(y * weights * log_p).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def train(dataset: Path) -> dict:
    """Huấn luyện mô hình hô hấp với GroupKFold theo bệnh nhân và xuất ONNX."""
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    mels, labels, groups, classes = _load_icbhi(dataset)
    if not mels:
        mels, labels, groups, classes = _load_folders(dataset)
    if not mels:
        raise ValueError(f"Không tìm thấy dữ liệu hợp lệ trong {dataset}")

    n_splits = min(5, len(np.unique(groups)))
    oof = np.zeros((len(labels), len(classes)), dtype=np.float32)
    if n_splits >= 2:
        for tr, va in GroupKFold(n_splits=n_splits).split(mels, labels, groups):
            net = _fit_model([mels[i] for i in tr], labels[tr], len(classes))
            device = next(net.parameters()).device
            with torch.no_grad():
                x_va = torch.tensor(np.stack([_fit_window(mels[i]) for i in va]))[:, None]
                preds = torch.cat([net(part.to(device)).cpu() for part in x_va.split(64)]).numpy()
            oof[va] = _softmax(preds)

    pred_cls = oof.argmax(axis=1)
    normal_idx = classes.index("normal") if "normal" in classes else 0
    spec = float(((pred_cls == normal_idx) & (labels == normal_idx)).sum()
                 / max(1, (labels == normal_idx).sum()))
    sens = float(((pred_cls != normal_idx) & (labels != normal_idx)).sum()
                 / max(1, (labels != normal_idx).sum()))
    metrics = {
        "samples": len(labels),
        "patients": int(len(np.unique(groups))),
        "classes": classes,
        "macro_f1": round(float(f1_score(labels, pred_cls, average="macro")), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "icbhi_score": round((sens + spec) / 2, 4),
    }

    final = _fit_model(mels, labels, len(classes)).cpu()
    MODEL.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 1, SETTINGS["mel_filters"], CLIP_FRAMES)
    onnx_path = MODEL / "model.onnx"
    torch.onnx.export(final, example, str(onnx_path), input_names=["mel"], output_names=["logits"],
                      dynamic_axes={"mel": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    (MODEL / "labels.json").write_text(json.dumps({
        "classes": classes,
        "names": {c: DEFAULT_LABELS.get(c, c) for c in classes},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "respiratory.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("wav", type=Path)
    p_train = sub.add_parser("train")
    p_train.add_argument("dataset", type=Path)
    args = parser.parse_args()
    if args.cmd == "predict":
        print(json.dumps(classify(audio.load(args.wav, RATE)), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(train(args.dataset), ensure_ascii=False, indent=2))
