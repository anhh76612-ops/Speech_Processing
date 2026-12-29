"""Tự nhận và cấu hình tài nguyên CPU/GPU cho ONNX Runtime, sherpa-onnx và PyTorch."""
from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from .config import CONFIG

T = TypeVar("T")

_ORT_GPU_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "ROCMExecutionProvider",
    "OpenVINOExecutionProvider",
)

_ORT_PROVIDER_MAP = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}


def _settings() -> dict:
    return CONFIG.get("runtime", {})


def device_preference() -> str:
    """Thiết bị ưu tiên từ config.toml hoặc biến môi trường XLTN_DEVICE."""
    raw = os.environ.get("XLTN_DEVICE") or _settings().get("device", "auto")
    return str(raw).strip().lower() or "auto"


def num_threads() -> int:
    """Số luồng CPU sử dụng. 0 trong cấu hình nghĩa là dùng toàn bộ luồng của máy."""
    raw = os.environ.get("XLTN_THREADS")
    configured = int(raw) if raw is not None else int(_settings().get("threads", 0))
    if configured > 0:
        return configured
    return max(1, os.cpu_count() or 1)


def onnx_providers(available: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Danh sách execution provider cho ONNX Runtime theo thứ tự ưu tiên."""
    if available is None:
        import onnxruntime
        available = onnxruntime.get_available_providers()
    available_set = set(available)
    pref = device_preference()

    if pref == "cpu":
        return ["CPUExecutionProvider"]

    selected: list[str] = []
    if pref == "auto":
        selected = [p for p in _ORT_GPU_PROVIDERS if p in available_set]
    elif pref in _ORT_PROVIDER_MAP:
        provider = _ORT_PROVIDER_MAP[pref]
        if provider in available_set:
            selected = [provider]

    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def onnx_session(model_path: str | Path):
    """Tạo InferenceSession tối ưu đa luồng CPU và tự dùng GPU nếu khả dụng."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = num_threads()
    options.inter_op_num_threads = 1
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = onnx_providers(onnxruntime.get_available_providers())
    try:
        return onnxruntime.InferenceSession(str(model_path), sess_options=options,
                                            providers=providers)
    except Exception:
        if providers == ["CPUExecutionProvider"]:
            raise
        return onnxruntime.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])


def _sherpa_has_cuda() -> bool:
    try:
        import sherpa_onnx
        lib_dir = Path(sherpa_onnx.__file__).parent / "lib"
        return lib_dir.is_dir() and any(lib_dir.glob("*cuda*"))
    except Exception:
        return False


def sherpa_providers() -> list[str]:
    """Danh sách provider thử lần lượt cho sherpa-onnx, luôn kết thúc bằng 'cpu'."""
    pref = device_preference()
    if pref == "cpu":
        return ["cpu"]
    if pref in ("cuda", "coreml"):
        return [pref, "cpu"]
    if pref == "auto":
        if _sherpa_has_cuda():
            return ["cuda", "cpu"]
        if sys.platform == "darwin":
            return ["coreml", "cpu"]
    return ["cpu"]


def create_sherpa(factory: Callable[[str, int], T]) -> T:
    """Khởi tạo mô hình sherpa-onnx với số luồng tối đa và tự lùi về CPU nếu GPU lỗi."""
    threads = num_threads()
    providers = sherpa_providers()
    for index, provider in enumerate(providers):
        try:
            return factory(provider, threads)
        except Exception:
            if index == len(providers) - 1:
                raise
    raise RuntimeError("Không khởi tạo được mô hình sherpa-onnx")


def torch_device(threads: int | None = None):
    """Trả về torch.device tốt nhất hiện có (CUDA > MPS > CPU) và cấu hình luồng CPU."""
    import torch

    pref = device_preference()
    cuda_ok = torch.cuda.is_available()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if pref == "cuda" and cuda_ok:
        return torch.device("cuda")
    if pref == "mps" and mps_ok:
        return torch.device("mps")
    if pref == "auto":
        if cuda_ok:
            return torch.device("cuda")
        if mps_ok:
            return torch.device("mps")

    torch.set_num_threads(threads if threads and threads > 0 else num_threads())
    return torch.device("cpu")
