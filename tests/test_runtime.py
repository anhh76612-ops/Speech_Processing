"""Kiểm tra cơ chế tự nhận CPU/GPU trong xltn.runtime."""
import os

from xltn import runtime


def test_num_threads_defaults_to_all_cpus(monkeypatch):
    monkeypatch.delenv("XLTN_THREADS", raising=False)
    monkeypatch.setattr(runtime, "_settings", lambda: {"threads": 0})
    assert runtime.num_threads() == max(1, os.cpu_count() or 1)


def test_num_threads_respects_env_and_config(monkeypatch):
    monkeypatch.delenv("XLTN_THREADS", raising=False)
    monkeypatch.setattr(runtime, "_settings", lambda: {"threads": 3})
    assert runtime.num_threads() == 3

    monkeypatch.setenv("XLTN_THREADS", "6")
    assert runtime.num_threads() == 6


def test_onnx_providers_prefers_gpu_then_cpu(monkeypatch):
    monkeypatch.delenv("XLTN_DEVICE", raising=False)
    monkeypatch.setattr(runtime, "_settings", lambda: {"device": "auto"})
    available = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert runtime.onnx_providers(available) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert runtime.onnx_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_onnx_providers_honors_cpu_override(monkeypatch):
    monkeypatch.setenv("XLTN_DEVICE", "cpu")
    available = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    assert runtime.onnx_providers(available) == ["CPUExecutionProvider"]


def test_sherpa_providers_and_fallback(monkeypatch):
    monkeypatch.setenv("XLTN_DEVICE", "cuda")
    assert runtime.sherpa_providers() == ["cuda", "cpu"]

    tried = []

    def factory(provider, threads):
        tried.append((provider, threads))
        if provider == "cuda":
            raise RuntimeError("no cuda runtime")
        return f"ok:{provider}:{threads}"

    monkeypatch.setenv("XLTN_THREADS", "4")
    assert runtime.create_sherpa(factory) == "ok:cpu:4"
    assert tried == [("cuda", 4), ("cpu", 4)]
