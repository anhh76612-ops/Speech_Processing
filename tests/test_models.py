"""Kiểm tra mô hình đã huấn luyện và API, không cần tải bộ dữ liệu."""
import io

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from xltn import audio, pretrained
from xltn.asr.commands import RATE
from xltn.asr.prepare import dictionary, grammar
from xltn.asr.recognize import MODEL, Recognizer, word_errors
from xltn.sound.classify import load_model
from xltn.sound.labels import NAMES
from xltn.tts.synthesize import synthesize
from xltn.web.app import app

client = TestClient(app)


needs_pretrained = pytest.mark.skipif(
    not all((pretrained.FOLDER / name).is_dir() for _, name, _ in pretrained.MODELS.values()),
    reason="chạy python -m xltn.pretrained trước")


def encode_aac(signal):
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="adts") as container:
        stream = container.add_stream("aac", rate=16000, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            signal[None].astype(np.float32), format="fltp", layout="mono")
        frame.sample_rate = 16000
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    return buffer.getvalue()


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
    response = client.post("/api/synthesize", json={"text": "mở cửa", "voice": "nam"})
    assert response.headers["content-type"] == "audio/wav"
    files = {"file": ("a.wav", response.content, "audio/wav")}
    assert client.post("/api/recognize", files=files).json()["command"] == "mở cửa"


@needs_pretrained
def test_api_natural_voice_is_understood():
    text = "hôm nay trời nắng đẹp chúng tôi đi học ở trường đại học"
    response = client.post("/api/synthesize", json={"text": text})
    files = {"file": ("a.wav", response.content, "audio/wav")}
    heard = client.post("/api/recognize", files=files).json()["text"]
    assert word_errors(text.split(), heard.split()) <= 2


@needs_pretrained
def test_api_reads_aac_named_wav():
    """Tệp AAC mang đuôi .wav, như bản ghi từ một số ứng dụng điện thoại."""
    encoded = encode_aac(synthesize("mở cửa"))
    files = {"file": ("ghi_am.wav", encoded, "audio/wav")}
    assert client.post("/api/recognize", files=files).status_code == 200


def test_loads_aac_with_correct_length():
    signal = synthesize("mở cửa")
    decoded = audio.load(encode_aac(signal), 16000)
    assert len(decoded) == pytest.approx(len(signal), abs=3000)
    assert np.abs(decoded).max() > 0.3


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
