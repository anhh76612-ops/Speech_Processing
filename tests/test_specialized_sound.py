"""Kiểm tra mô-đun sàng lọc hô hấp (16 kHz) và phân loại loài chim (32 kHz)."""
import io

import numpy as np
from fastapi.testclient import TestClient

from xltn import audio
from xltn.pretrained import ModelUnavailable
from xltn.sound import birds, respiratory
from xltn.web.app import app

client = TestClient(app)


def _wav_file(signal: np.ndarray, rate: int):
    buf = io.BytesIO()
    audio.save(buf, signal, rate)
    return {"file": ("sample.wav", buf.getvalue(), "audio/wav")}


def test_respiratory_log_mel_and_bandpass():
    t = np.arange(respiratory.RATE * 2) / respiratory.RATE
    signal = 0.4 * np.sin(2 * np.pi * 500 * t) + 0.5 * np.sin(2 * np.pi * 25 * t)
    mel = respiratory.log_mel(signal)
    assert mel.dtype == np.float32
    assert mel.shape[0] == respiratory.SETTINGS["mel_filters"]
    assert mel.shape[1] > 10


def test_birds_log_mel_preserves_high_frequency_and_extracts_active_clips():
    rate = birds.RATE
    assert rate == 32000
    t = np.arange(rate * 12) / rate
    # Bản ghi 12 giây chỉ có tiếng chim tần số 6 kHz ở giây 6..8.
    signal = 0.005 * np.random.default_rng(0).standard_normal(len(t))
    signal[6 * rate: 8 * rate] += 0.4 * np.sin(2 * np.pi * 6000 * t[6 * rate: 8 * rate])
    clips = birds.extract_active_clips(signal, max_clips=1)
    assert len(clips) == 1
    assert len(clips[0]) == round(birds.SETTINGS["clip_seconds"] * rate)
    assert np.abs(clips[0]).max() > 0.25

    mel = birds.log_mel(clips[0])
    assert mel.dtype == np.float32
    assert mel.shape[0] == birds.SETTINGS["mel_filters"]


def test_specialized_endpoints_return_503_when_models_missing(monkeypatch):
    def missing():
        raise ModelUnavailable("Chưa có mô hình")

    monkeypatch.setattr(respiratory, "_load", missing)
    monkeypatch.setattr(birds, "_load", missing)
    tone16 = 0.3 * np.sin(2 * np.pi * 400 * np.arange(16000) / 16000)
    tone32 = 0.3 * np.sin(2 * np.pi * 4000 * np.arange(32000) / 32000)
    assert client.post("/api/classify/respiratory", files=_wav_file(tone16, 16000)).status_code == 503
    assert client.post("/api/classify/bird", files=_wav_file(tone32, 32000)).status_code == 503


def test_respiratory_and_bird_max_pooling_and_endpoints(monkeypatch):
    class FakeSession:
        def __init__(self, outputs):
            self.outputs = outputs

        def run(self, _names, feed):
            batch = feed["mel"].shape[0]
            return [self.outputs[:batch]]

    # Cửa sổ 0 bình thường, cửa sổ 1 có ran rít rất rõ -> max-pooling phải bắt được ở cửa sổ 1.
    resp_meta = {"classes": ["normal", "crackle", "wheeze", "both"],
                 "names": respiratory.DEFAULT_LABELS}
    resp_logits = np.array([[4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]], dtype=np.float32)
    monkeypatch.setattr(respiratory, "_load", lambda: (resp_meta, FakeSession(resp_logits)))

    sig16 = 0.3 * np.sin(2 * np.pi * 400 * np.arange(16000 * 6) / 16000)
    r1 = client.post("/api/classify/respiratory", files=_wav_file(sig16, 16000))
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["key"] == "wheeze"
    assert body1["peak_seconds"] > 0
    assert "tham khảo" in body1["disclaimer"]

    # Chim hót: cửa sổ 1 phát hiện chào mào (logit 4.0 -> prob ~0.98).
    bird_meta = {"classes": ["chao_mao", "hoa_mi"], "names": {"chao_mao": "Chào mào", "hoa_mi": "Họa mi"}}
    bird_logits = np.array([[-3.0, -3.0], [4.0, -2.0]], dtype=np.float32)
    monkeypatch.setattr(birds, "_load", lambda: (bird_meta, FakeSession(bird_logits)))

    sig32 = 0.3 * np.sin(2 * np.pi * 5000 * np.arange(32000 * 8) / 32000)
    r2 = client.post("/api/classify/bird", files=_wav_file(sig32, 32000))
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["key"] == "chao_mao"
    assert body2["label"] == "Chào mào"
    assert body2["sure"] is True
    assert body2["peak_seconds"] > 0


def test_model_routes():
    for route, api in [("speech", "recognize"), ("bird", "classify/bird"),
                       ("respiratory", "classify/respiratory")]:
        page = client.get(f"/{route}")
        assert page.status_code == 200
        assert f'href="/{route}" data-api="/api/{api}"' in page.text
