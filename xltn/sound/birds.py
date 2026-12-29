"""Phân loại loài chim dựa trên tiếng chim hót ở tần số lấy mẫu 32 kHz (dải 500–15.000 Hz).

    python -m xltn.sound.birds predict tieng_chim.wav
    python -m xltn.sound.birds train data/birdclef_vn --noise-dir data/ESC-50/audio
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .. import audio
from ..config import CONFIG, MODELS, ROOT
from ..pretrained import ModelUnavailable
from ..runtime import onnx_session, torch_device

SETTINGS = CONFIG["sound"]["birds"]
MODEL = MODELS / "birds"
RATE, FFT, HOP = SETTINGS["rate"], SETTINGS["fft"], SETTINGS["hop"]
CLIP_FRAMES = round(SETTINGS["clip_seconds"] * RATE / HOP)
HOP_FRAMES = max(1, round(SETTINGS["hop_seconds"] * RATE / HOP))


@lru_cache(maxsize=1)
def _filters() -> np.ndarray:
    return audio.mel_filters(RATE, FFT, SETTINGS["mel_filters"],
                             SETTINGS["low_hz"], SETTINGS["high_hz"])


def log_mel(signal: np.ndarray) -> np.ndarray:
    """Phổ log-mel (128, frames) float32 trong dải 500–15.000 Hz, dùng chung train và suy luận."""
    if len(signal) < RATE // 5:
        raise ValueError("Đoạn âm thanh quá ngắn (cần ít nhất 0,2 giây)")
    peak = float(np.abs(signal).max())
    if peak < 1e-5:
        raise ValueError("Đoạn âm thanh im lặng")
    normed = np.pad(signal / peak, (0, max(0, FFT + 4 * HOP - len(signal))))
    frames = np.lib.stride_tricks.sliding_window_view(normed, FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)) ** 2
    mel = np.log(power @ _filters().T + 1e-6)
    return ((mel - mel.mean()) / (mel.std() + 1e-6)).T.astype(np.float32)


def extract_active_clips(signal: np.ndarray, max_clips: int = 3) -> list[np.ndarray]:
    """Trích các đoạn 5 giây có năng lượng tiếng chim (1–10 kHz) cao nhất từ bản ghi dài."""
    clip_len = round(SETTINGS["clip_seconds"] * RATE)
    if len(signal) <= clip_len:
        return [signal]
    low, high = SETTINGS["energy_band_hz"]
    sos = butter(4, [low / (RATE / 2), min(0.99, high / (RATE / 2))],
                 btype="bandpass", output="sos")
    band = sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))
    step = clip_len // 2
    starts = list(range(0, len(signal) - clip_len + 1, step))
    energies = [float(np.mean(band[s:s + clip_len] ** 2)) for s in starts]
    order = np.argsort(energies)[::-1]
    chosen: list[int] = []
    for idx in order:
        s = starts[int(idx)]
        if all(abs(s - prev) >= clip_len // 2 for prev in chosen):
            chosen.append(s)
        if len(chosen) >= max_clips:
            break
    return [signal[s:s + clip_len] for s in sorted(chosen)]


def _fit_window(mel: np.ndarray, start: int = 0) -> np.ndarray:
    return np.take(mel, np.arange(start, start + CLIP_FRAMES) % mel.shape[1], axis=1)


def _windows(mel: np.ndarray) -> tuple[np.ndarray, list[float]]:
    starts = list(range(0, max(1, mel.shape[1] - CLIP_FRAMES + 1), HOP_FRAMES))
    if mel.shape[1] > CLIP_FRAMES and starts[-1] + CLIP_FRAMES < mel.shape[1]:
        starts.append(mel.shape[1] - CLIP_FRAMES)
    batch = np.stack([_fit_window(mel, s) for s in starts])[:, None]
    times = [round(s * HOP / RATE, 2) for s in starts]
    return batch.astype(np.float32), times


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@lru_cache(maxsize=1)
def _load():
    model_path = MODEL / "model.onnx"
    labels_path = MODEL / "labels.json"
    if not model_path.is_file() or not labels_path.is_file():
        raise ModelUnavailable(
            "Chưa có mô hình phân loại loài chim (models/birds/model.onnx). "
            "Hãy huấn luyện bằng `python -m xltn.sound.birds train <thu_muc_du_lieu>`."
        )
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    return meta, onnx_session(model_path)


def classify(signal: np.ndarray, top: int = 5) -> dict:
    """Phân loại đa nhãn loài chim từ tín hiệu 32 kHz bằng max-pooling theo cửa sổ 5 giây."""
    meta, session = _load()
    classes: list[str] = meta["classes"]
    names: dict[str, str] = meta.get("names", {})
    batch, times = _windows(log_mel(signal))
    probs = _sigmoid(session.run(None, {"mel": batch})[0])

    # Max-pooling theo cửa sổ: giữ đúng xác suất ở đoạn chim thực sự hót.
    pooled = probs.max(axis=0)
    order = np.argsort(pooled)[::-1]
    threshold = float(SETTINGS["threshold"])
    detected = []
    for idx in order[:top]:
        i = int(idx)
        score = float(pooled[i])
        if score >= threshold or not detected:
            detected.append({
                "key": classes[i],
                "label": names.get(classes[i], classes[i]),
                "score": round(score, 4),
                "peak_seconds": times[int(np.argmax(probs[:, i]))],
            })
    best = detected[0]
    return {
        "key": best["key"],
        "label": best["label"],
        "score": best["score"],
        "sure": best["score"] >= threshold,
        "peak_seconds": best["peak_seconds"],
        "detected": [item for item in detected if item["score"] >= threshold],
        "candidates": detected,
    }


def _process_file(job: tuple[Path, int, int]) -> list[tuple[np.ndarray, int, str]]:
    path, label_idx, max_clips = job
    try:
        signal = audio.load(path, RATE)
    except audio.UnreadableAudio:
        return []
    # Giới hạn tối đa 60 giây đầu để tránh giải mã các bản ghi hiện trường dài 5–10 phút.
    signal = signal[:60 * RATE]
    out: list[tuple[np.ndarray, int, str]] = []
    for clip in extract_active_clips(signal, max_clips=max_clips):
        try:
            out.append((log_mel(clip), label_idx, str(path)))
        except ValueError:
            continue
    return out


def _load_dataset(root: Path, max_clips: int = 3,
                  max_species: int = 0, max_per_class: int = 0):
    """Hỗ trợ cả định dạng BirdCLEF (train_metadata.csv + train_audio/) và thư mục theo loài."""
    meta_csv = root / "train_metadata.csv"
    by_label: dict[str, list[Path]] = {}
    if meta_csv.is_file():
        audio_root = root / "train_audio"
        with open(meta_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rel = row.get("filename") or row.get("path")
                label = row.get("primary_label") or row.get("label")
                if rel and label and (audio_root / rel).is_file():
                    by_label.setdefault(label, []).append(audio_root / rel)
    else:
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() in {".wav", ".ogg", ".flac", ".mp3"}:
                    by_label.setdefault(folder.name, []).append(path)

    ranked = sorted(by_label.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if max_species > 0:
        ranked = ranked[:max_species]

    items: list[tuple[Path, str]] = []
    for label, paths in ranked:
        chosen = paths[:max_per_class] if max_per_class > 0 else paths
        items.extend((p, label) for p in chosen)

    classes = sorted({label for _, label in items})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    jobs = [(path, class_to_idx[label], max_clips) for path, label in items]
    workers = max(1, os.cpu_count() or 1)
    print(f"Đang trích đặc trưng {len(jobs)} bản ghi ({len(classes)} loài) bằng {workers} luồng CPU...",
          flush=True)

    mels, labels, groups = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, rows in enumerate(pool.map(_process_file, jobs, chunksize=8), 1):
            for mel, label_idx, group in rows:
                mels.append(mel)
                labels.append(label_idx)
                groups.append(group)
            if done % 500 == 0 or done == len(jobs):
                print(f"  Đã xử lý {done}/{len(jobs)} bản ghi ({len(mels)} đoạn 5s)", flush=True)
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

    class BirdNetLite(nn.Module):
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

    return BirdNetLite()


def _augment(mel: np.ndarray, rng: np.random.Generator, noises: list[np.ndarray]) -> np.ndarray:
    out = _fit_window(mel, int(rng.integers(max(1, mel.shape[1]))))
    if noises and rng.random() < 0.5:
        bg = _fit_window(noises[int(rng.integers(len(noises)))], int(rng.integers(CLIP_FRAMES)))
        alpha = float(rng.uniform(0.1, 0.35))
        out = (1 - alpha) * out + alpha * bg
    for _ in range(2):
        w, at = int(rng.integers(0, 12)), int(rng.integers(0, max(1, out.shape[0] - 12)))
        out[at:at + w] = 0
        w, at = int(rng.integers(0, 30)), int(rng.integers(0, max(1, CLIP_FRAMES - 30)))
        out[:, at:at + w] = 0
    return out.astype(np.float32)


def _fit_model(mels: list[np.ndarray], labels: np.ndarray, num_classes: int,
               noises: list[np.ndarray], tag: str = ""):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    device = torch_device()
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    base_model = _build_net(num_classes).to(device)
    gpu_count = torch.cuda.device_count() if use_cuda else 0
    model = nn.DataParallel(base_model) if gpu_count > 1 else base_model

    base_batch = SETTINGS["batch"] * (2 if use_cuda else 1) * max(1, gpu_count)
    batch_size = min(base_batch, max(4, len(mels)))
    epochs = SETTINGS["epochs"]
    steps = max(1, epochs * max(1, len(mels) // batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, SETTINGS["learning_rate"], total_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    targets = F.one_hot(torch.tensor(labels, device=device), num_classes).float()

    print(f"Huấn luyện {tag}trên {device} ({gpu_count} GPU), batch={batch_size}, {epochs} epochs...",
          flush=True)
    for epoch in range(epochs):
        order = rng.permutation(len(mels))
        total_loss, batches = 0.0, 0
        for start in range(0, len(mels) - batch_size + 1, batch_size):
            chosen = order[start:start + batch_size]
            x = torch.tensor(np.stack([_augment(mels[i], rng, noises) for i in chosen]),
                             device=device)[:, None]
            y = targets[chosen]
            mix = float(rng.beta(SETTINGS["mixup"], SETTINGS["mixup"]))
            other = torch.randperm(len(chosen), device=device)
            # Đa nhãn: giữ xác suất cả hai loài khi trộn chồng lên nhau.
            x = mix * x + (1 - mix) * x[other]
            y = torch.maximum(y * mix, y[other] * (1 - mix))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                loss = F.binary_cross_entropy_with_logits(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total_loss += float(loss.item())
            batches += 1
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch + 1}/{epochs} - loss={total_loss / max(1, batches):.4f}", flush=True)
    return base_model.eval()


def train(dataset: Path, noise_dir: Path | None = None,
          max_species: int = 0, max_per_class: int = 0) -> dict:
    """Huấn luyện mô hình phân loại loài chim (chia theo bản ghi gốc) và xuất ONNX."""
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit

    mels, labels, groups, classes = _load_dataset(
        dataset, max_species=max_species, max_per_class=max_per_class)
    if not mels:
        raise ValueError(f"Không tìm thấy dữ liệu chim hót hợp lệ trong {dataset}")

    noises: list[np.ndarray] = []
    if noise_dir and noise_dir.is_dir():
        for wav in sorted(noise_dir.glob("*.wav"))[:200]:
            try:
                noises.append(log_mel(audio.load(wav, RATE)))
            except (ValueError, audio.UnreadableAudio):
                continue

    val_metrics = {}
    if len(np.unique(groups)) >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SETTINGS["seed"])
        tr, va = next(splitter.split(mels, labels, groups))
        net = _fit_model([mels[i] for i in tr], labels[tr], len(classes), noises, tag="(val) ")
        device = next(net.parameters()).device
        with torch.no_grad():
            x_va = torch.tensor(np.stack([_fit_window(mels[i]) for i in va]))[:, None]
            logits = torch.cat([net(part.to(device)).cpu() for part in x_va.split(128)]).numpy()
        preds = logits.argmax(axis=1)
        val_metrics = {
            "val_accuracy": round(float((preds == labels[va]).mean()), 4),
            "val_macro_f1": round(float(f1_score(labels[va], preds, average="macro")), 4),
        }

    final = _fit_model(mels, labels, len(classes), noises, tag="(final) ").cpu()
    MODEL.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 1, SETTINGS["mel_filters"], CLIP_FRAMES)
    torch.onnx.export(final, example, str(MODEL / "model.onnx"),
                      input_names=["mel"], output_names=["logits"],
                      dynamic_axes={"mel": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    (MODEL / "labels.json").write_text(json.dumps({
        "classes": classes,
        "names": {c: c for c in classes},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = {"clips": len(labels), "recordings": int(len(np.unique(groups))),
               "species": len(classes), **val_metrics}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "birds.json").write_text(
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
    p_train.add_argument("--noise-dir", type=Path, default=None)
    p_train.add_argument("--max-species", type=int, default=0,
                         help="Giới hạn top N loài nhiều mẫu nhất (0 = tất cả)")
    p_train.add_argument("--max-per-class", type=int, default=0,
                         help="Giới hạn tối đa số bản ghi mỗi loài (0 = tất cả)")
    args = parser.parse_args()
    if args.cmd == "predict":
        print(json.dumps(classify(audio.load(args.wav, RATE)), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(train(args.dataset, args.noise_dir, args.max_species, args.max_per_class),
                         ensure_ascii=False, indent=2))
