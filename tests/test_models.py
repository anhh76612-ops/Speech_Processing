"""Kiểm tra mô hình đã huấn luyện và API, không cần tải bộ dữ liệu."""
import io
import re

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from xltn import audio, pretrained
from xltn.asr.features import PAD_SECONDS, RATE, extract
from xltn.asr.lexicon import pronounce
from xltn.asr.recognize import MODEL, Recognizer, word_errors
from xltn.config import CONFIG
from xltn.sound.classify import _load
from xltn.sound.labels import NAMES, OTHER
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


def test_saved_dictionary_matches_code():
    for line in (MODEL / "vi.dic").read_text("utf-8").splitlines():
        word, *phones = line.split()
        assert phones == pronounce(word)


def test_word_errors():
    assert word_errors("bật đèn".split(), "tắt đèn".split()) == 1
    assert word_errors("bật ti vi".split(), []) == 3


def narrow(text):
    return audio.resample(synthesize(text), 16000, RATE)


def test_command_list_can_be_changed():
    """Lệnh chưa từng huấn luyện vẫn vào được văn phạm. Bước từ chối còn hay loại các lệnh này."""
    recognizer = Recognizer(phrases=["phát nhạc", "gọi điện thoại", "đặt báo thức"])
    features = extract(narrow("đặt báo thức"), PAD_SECONDS)
    assert recognizer._decode(features, "commands") == "đặt báo thức"


def test_silence_is_not_a_command():
    assert Recognizer().command(np.zeros(RATE)) == ""


def test_sound_model_knows_every_label():
    assert set(NAMES) <= set(_load()[1].classes_)


def test_every_sound_has_a_picture():
    for label in NAMES:
        assert client.get(f"/static/sounds/{label}.svg").status_code == 200, label


def test_options_come_from_config():
    options = client.get("/api/options").json()
    assert options["commands"] == CONFIG["asr"]["commands"]["phrases"]
    assert sum(map(len, options["sounds"].values())) == len(NAMES)


@needs_pretrained
def test_api_natural_voice_is_understood():
    text = "hôm nay trời nắng đẹp chúng tôi đi học ở trường đại học"
    response = client.post("/api/synthesize", json={"text": text, "voice": "co_san"})
    files = {"file": ("a.wav", response.content, "audio/wav")}
    heard = client.post("/api/recognize", files=files).json()["neural"]
    assert word_errors(text.split(), heard.split()) <= 2


@needs_pretrained
def test_api_reads_aac_named_wav():
    """Tệp AAC mang đuôi .wav, như bản ghi từ một số ứng dụng điện thoại."""
    encoded = encode_aac(synthesize("mở cửa"))
    files = {"file": ("ghi_am.wav", encoded, "audio/wav")}
    assert client.post("/api/recognize", files=files).status_code == 200


def test_api_recognition_preview(monkeypatch):
    def transcribe(signal):
        assert len(signal) == 16000
        return "mở cửa"

    monkeypatch.setattr("xltn.asr.speech.transcribe", transcribe)
    signal = 0.3 * np.sin(np.arange(16000) * 0.1)
    response = client.post("/api/recognize/preview", files=wav(signal))
    assert response.status_code == 200
    assert response.json() == {"text": "mở cửa"}


def test_loads_aac_with_correct_length():
    signal = synthesize("mở cửa")
    decoded = audio.load(encode_aac(signal), 16000)
    assert len(decoded) == pytest.approx(len(signal), abs=3000)
    assert np.abs(decoded).max() > 0.3


def test_api_classify_and_vocode():
    noise = 0.3 * np.random.default_rng(0).standard_normal(16000)
    assert client.post("/api/classify", files=wav(noise)).json()["label"] in {*NAMES.values(), OTHER}
    assert client.post("/api/vocode?pitch=1.2", files=wav(noise)).status_code == 200


def test_page_and_its_files_are_served_locally():
    """Trang phải chạy được khi không có mạng, nên mọi tệp nằm trong web/static."""
    page = client.get("/").text
    assert "http" not in page.replace("http-equiv", "")
    for path in re.findall(r'(?:href|src)="(static/[^"]+)"', page):
        response = client.get(f"/{path}")
        assert response.status_code == 200, path
        for font in re.findall(r"url\((fonts/[^)]+)\)", response.text):
            assert client.get(f"/static/{font}").status_code == 200, font


@needs_pretrained
def test_api_classify_reports_shares():
    noise = 0.3 * np.random.default_rng(0).standard_normal(16000 * 3)
    result = client.post("/api/classify", files=wav(noise)).json()
    assert not result["speech"] and result["shares"]["voice"] == 0
    assert sum(result["shares"].values()) == 100

    text = "hôm nay trời nắng đẹp chúng tôi đi học ở trường đại học"
    spoken = client.post("/api/synthesize", json={"text": text, "voice": "co_san"})
    files = {"file": ("a.wav", spoken.content, "audio/wav")}
    result = client.post("/api/classify", files=files).json()
    assert result["speech"] and result["shares"]["voice"] > 80
    assert sum(result["shares"].values()) == 100


@pytest.mark.parametrize("path", ["recognize", "recognize/preview", "classify", "vocode"])
def test_api_rejects_non_audio(path):
    files = {"file": ("a.wav", b"khong phai am thanh", "audio/wav")}
    assert client.post(f"/api/{path}", files=files).status_code == 415


def test_api_rejects_silence_and_empty_text():
    assert client.post("/api/recognize/preview", files=wav(np.zeros(16000))).status_code == 422
    assert client.post("/api/classify", files=wav(np.zeros(16000))).status_code == 422
    assert client.post("/api/synthesize", json={"text": "..."}).status_code == 422


def test_api_rejects_out_of_range_values():
    assert client.post("/api/synthesize", json={"text": "a", "speed": 9}).status_code == 422
    assert client.post("/api/synthesize", json={"text": "a", "voice": "la"}).status_code == 422
