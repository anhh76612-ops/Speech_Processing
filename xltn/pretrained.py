"""Tải hai mô hình có sẵn từ GitHub của sherpa-onnx (khoảng 95 MB, chỉ tải một lần).

    python -m xltn.pretrained
"""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "models" / "pretrained"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS = {
    "asr": ("asr-models", "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09",
            "da8b637947091829d7ee9eda23da2a4ec7caa399233a3f4e34eb719fb2ea6b9b"),
    "tts": ("tts-models", "vits-piper-vi_VN-vais1000-medium",
            "fa1367710767d36ed5cf13b4a449e20c35ffd12791c2e47c2e64142bfa55551a"),
}
_locks = {kind: threading.Lock() for kind in MODELS}


class ModelUnavailable(RuntimeError):
    """Chưa tải được mô hình, thường do mất mạng."""


def path_of(kind: str) -> Path:
    """Thư mục của mô hình; tải về nếu chưa có."""
    release, name, digest = MODELS[kind]
    target = FOLDER / name
    with _locks[kind]:
        if not target.is_dir():
            _download(f"{RELEASES}/{release}/{name}.tar.bz2", digest, target)
    return target


def _download(url: str, digest: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {target.name}...", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        archive = Path(folder) / "model.tar.bz2"
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as out:
                shutil.copyfileobj(response, out)
        except OSError as error:
            raise ModelUnavailable("Chưa tải được mô hình. Kiểm tra mạng rồi thử lại.") from error
        with open(archive, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ModelUnavailable("Mô hình tải về bị hỏng. Hãy thử lại.")
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        # Đổi tên ở bước cuối, nên không bao giờ có thư mục mô hình tải dở.
        (Path(folder) / target.name).rename(target)


if __name__ == "__main__":
    for kind in MODELS:
        print(path_of(kind))
