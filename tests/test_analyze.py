import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from xltn import audio
from xltn.web import app as web

client = TestClient(web.app)


def upload(signal):
    buf = io.BytesIO()
    audio.save(buf, signal, 48000)
    return {"file": ("mixed.wav", buf.getvalue(), "audio/wav")}


def test_mixed_audio_keeps_overlap_and_original_time(monkeypatch):
    from xltn.sound import yamnet

    scores = np.zeros((20, 521))
    scores[:15, 0] = .92
    scores[5:15, 70] = .85
    scores[5:15, 67] = .9
    scores[12:20, 107] = .78
    scores[1, 42] = .6
    monkeypatch.setattr(yamnet, "scores", lambda x: scores)
    monkeypatch.setattr(yamnet, "_load", lambda: (None, ["Animal"] * 521))
    heard = web.speech.Heard(4, np.ones(1, bool), np.ones(1, bool), "xin chào các bạn")
    monkeypatch.setattr(web.speech, "listen", lambda x: heard)
    monkeypatch.setattr(web.sound, "classify", lambda x: {"score": .5})

    class Recognizer:
        def transcribe(self, signal):
            return ""

        def command(self, signal):
            return ""

    monkeypatch.setattr(web, "recognizer", Recognizer)
    monkeypatch.setattr(web.respiratory, "classify", lambda x: pytest.fail("automatic respiratory inference"))
    clips = []

    def bird(clip):
        clips.append(len(clip))
        return {"detected": [{"label": "Sẻ", "score": .8, "peak_seconds": 0}]}

    monkeypatch.setattr(web.birds, "classify", bird)
    response = client.post("/api/analyze", files=upload(np.sin(np.arange(480000) * .1)))
    assert response.status_code == 200
    result = response.json()
    events = {e["key"]: e for e in result["events"]}
    assert "yamnet-67" not in events
    assert events["dog"]["start"] == 2.4
    assert events["speech"]["end"] > events["bird"]["start"] == 5.76
    assert events["bird"]["end"] == 10
    assert result["recognized"]["neural"] == "xin chào các bạn"
    assert result["suggestions"] == ["respiratory"]
    assert clips == [160000]
    assert result["birds"][0]["peak_seconds"] == 5


def test_router_preserves_gaps_and_uncertain_birds(monkeypatch):
    from xltn.sound import yamnet

    scores = np.zeros((8, 521))
    scores[[0, 6], 69] = .8
    scores[3, 106] = .2
    monkeypatch.setattr(yamnet, "scores", lambda x: scores)
    events, suggestions = yamnet.detect(np.ones(64000))
    assert [event["key"] for event in events] == ["dog", "dog"]
    assert suggestions == ["bird"]


def test_analyze_rejects_invalid_audio():
    assert client.post("/api/analyze", files=upload(np.zeros(48000))).status_code == 422
    assert client.post("/api/analyze", files={"file": ("x.wav", b"bad")}).status_code == 415
