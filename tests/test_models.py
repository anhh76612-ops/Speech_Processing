"""Kiểm tra mô hình đã huấn luyện và API, không cần tải bộ dữ liệu."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from xltn import audio
from xltn.asr.commands import RATE
from xltn.asr.prepare import dictionary, grammar
from xltn.asr.recognize import MODEL, Recognizer, word_errors
from xltn.sound.classify import load_model
from xltn.sound.labels import NAMES
from xltn.tts.synthesize import synthesize
from xltn.web.app import app

client = TestClient(app)


def wav(signal, rate=16000):
    buffer = io.BytesIO()
    audio.save(buffer, signal, rate)
    return {"file": ("a.wav", buffer.getvalue(), "audio/wav")}


def test_saved_language_files_match_code():
    saved = dict(line.split(" ", 1) for line in (MODEL / "vi.dic").read_text("utf-8").splitlines())
    assert saved == {word: " ".join(phones) for word, phones in dictionary().items()}
    assert (MODEL / "vi.gram").read_text("utf-8") == grammar()


def test_word_errors():
    assert word_errors("bật đèn".split(), "tắt đèn".split()) == 1
    assert word_errors("bật ti vi".split(), []) == 3


def test_recognizes_synthesized_command():
    signal = audio.resample(synthesize("mở cửa"), 16000, RATE)
    assert Recognizer().recognize(signal).text == "mở cửa"


def test_silence_is_not_a_command():
    assert not Recognizer().recognize(np.zeros(RATE)).accepted


def test_sound_model_knows_every_label():
    assert set(load_model().classes_) == set(NAMES)


def test_api_synthesize_then_recognize():
    response = client.post("/api/synthesize", json={"text": "mở cửa"})
    assert response.headers["content-type"] == "audio/wav"
    files = {"file": ("a.wav", response.content, "audio/wav")}
    assert client.post("/api/recognize", files=files).json()["text"] == "mở cửa"


def test_api_classify_and_vocode():
    noise = 0.3 * np.random.default_rng(0).standard_normal(16000)
    assert client.post("/api/classify", files=wav(noise)).json()["label"] in NAMES.values()
    assert client.post("/api/vocode?pitch=1.2", files=wav(noise)).status_code == 200


@pytest.mark.parametrize("path", ["recognize", "classify", "vocode"])
def test_api_rejects_non_audio(path):
    files = {"file": ("a.wav", b"khong phai am thanh", "audio/wav")}
    assert client.post(f"/api/{path}", files=files).status_code == 415


def test_api_rejects_silence_and_empty_text():
    assert client.post("/api/classify", files=wav(np.zeros(16000))).status_code == 422
    assert client.post("/api/synthesize", json={"text": "..."}).status_code == 422
