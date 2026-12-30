"""Tải Zipformer, Piper và YAMNet ONNX một lần.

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


_yamnet_lock = threading.Lock()
_YAMNET_URL = "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf"
_YAMNET_FILES = {
    "yamnet.onnx": "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
    "yamnet_class_map.csv": "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
}


def yamnet_path() -> Path:
    target = FOLDER / "yamnet"
    with _yamnet_lock:
        target.mkdir(parents=True, exist_ok=True)
        for name, digest in _YAMNET_FILES.items():
            path = target / name
            if path.is_file():
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() == digest:
                        continue
            with tempfile.TemporaryDirectory(dir=target) as folder:
                temp = Path(folder) / name
                try:
                    with urllib.request.urlopen(f"{_YAMNET_URL}/{name}", timeout=60) as response:
                        with temp.open("wb") as out:
                            shutil.copyfileobj(response, out)
                except OSError as error:
                    raise ModelUnavailable("Không tải được YAMNet. Kiểm tra kết nối mạng.") from error
                with temp.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                        raise ModelUnavailable("Tệp YAMNet không đúng mã kiểm tra.")
                temp.replace(path)
    return target


if __name__ == "__main__":
    for kind in MODELS:
        print(path_of(kind))
    print(yamnet_path())
