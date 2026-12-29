import asyncio
import json

import httpx
import numpy as np

from xltn.asr import speech
from xltn.web.app import app, live_events


def test_live_keeps_words_across_pauses_and_bounds_decode(monkeypatch):
    lengths = []

    def decode(signal, live):
        lengths.append(len(signal))
        return ("xin chào" if signal.max() > 0.5 else "các bạn"), []

    monkeypatch.setattr(speech, "_decode", decode)
    live = speech.LiveTranscript()
    assert live.update(np.zeros(8000)) == ""
    assert live.update(np.ones(8000)) == "xin chào"
    assert live.update(np.zeros(8000)) == "xin chào"
    for _ in range(20):
        result = live.update(np.full(8000, 0.2))
    assert result.startswith("xin chào các bạn")
    assert max(lengths) <= 4 * speech.RATE


def test_live_sse(monkeypatch):
    monkeypatch.setattr(speech, "_decode", lambda signal, live: ("xin chào" if len(signal) == 6400 else "xin chào bạn", []))

    async def stream():
        response = live_events()
        assert response.media_type == "text/event-stream"
        events = response.body_iterator
        ready = await anext(events)
        headers = {"X-Recording": json.loads(ready.split("data: ")[1])}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            url = "/api/recognize/live"
            chunk = np.full(6400, 5000, dtype="<i2").tobytes()
            assert (await client.post(url, headers=headers, content=b"x")).status_code == 422
            assert (await client.post(url, headers=headers, content=chunk)).status_code == 204
            assert await anext(events) == "event: partial\ndata: \"xin chào\"\n\n"
            assert (await client.post(url + "?rate=48000", headers=headers, content=chunk)).status_code == 409
            assert (await client.post(url + "?final=true", headers=headers, content=chunk[:1200])).status_code == 204
            assert await anext(events) == "event: final\ndata: \"xin chào bạn\"\n\n"
            assert await anext(events, None) is None
            assert (await client.post(url, headers=headers, content=chunk)).status_code == 404

    asyncio.run(stream())


def test_live_does_not_decode_again_during_silence(monkeypatch):
    calls = []

    def decode(signal, live):
        calls.append(len(signal))
        return "xin chào", []

    monkeypatch.setattr(speech, "_decode", decode)
    live = speech.LiveTranscript()
    assert live.update(np.ones(16000)) == "xin chào"
    assert live.update(np.zeros(4800)) == "xin chào"
    assert len(calls) == 1


def test_live_ignores_ambient_noise_and_clicks_before_speech(monkeypatch):
    calls = []
    monkeypatch.setattr(speech, "_decode", lambda signal, live: (calls.append(len(signal)) or "đây", []))
    rng = np.random.default_rng(0)
    live = speech.LiveTranscript()

    # Tạp âm nền nhẹ (vượt min_peak=0.005 cũ nhưng dưới ngưỡng tiếng nói) không được kích hoạt giải mã.
    ambient = (0.006 * rng.standard_normal(8000)).astype(np.float32)
    assert live.update(ambient) == ""

    # Tiếng click chuột/bấm micro ngắn 1 khung (< 40 ms) cũng không được kích hoạt giải mã.
    click = np.zeros(8000, dtype=np.float32)
    click[1000:1150] = 0.2
    assert live.update(click) == ""
    assert live.update(ambient, final=True) == ""
    assert calls == []


def test_live_adapts_to_outside_noise_floor(monkeypatch):
    calls = []
    monkeypatch.setattr(speech, "_decode", lambda signal, live: (calls.append(len(signal)) or "xin chào", []))
    rng = np.random.default_rng(1)
    live = speech.LiveTranscript()

    # Nền nhiễu phòng khoảng 0.02 RMS đẩy ngưỡng thích ứng lên ~0.05 RMS.
    room = (0.02 * rng.standard_normal(8000)).astype(np.float32)
    assert live.update(room) == ""
    # Tiếng nói/ồn xa bên ngoài khoảng 0.035 RMS vẫn bị chặn.
    distant = (0.035 * rng.standard_normal(8000)).astype(np.float32)
    assert live.update(distant) == ""
    assert calls == []
    # Giọng nói gần micro (0.2 RMS) vượt xa nền nhiễu vẫn nhận bình thường.
    assert live.update(np.full(8000, 0.2, dtype=np.float32)) == "xin chào"
    assert len(calls) == 1
