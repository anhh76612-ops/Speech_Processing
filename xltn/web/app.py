"""Giao diện web cho ba chức năng.

    uvicorn xltn.web.app:app --port 8000
"""
from __future__ import annotations

import io
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import audio
from ..asr import speech
from ..asr.features import RATE as ASR_RATE
from ..asr.recognize import Recognizer
from ..config import CONFIG
from ..pretrained import ModelUnavailable
from ..sound import classify as sound
from ..sound.labels import GROUPS
from ..tts import lpc, natural
from ..tts.synthesize import synthesize
from ..tts.vocoder import convert

LIMITS = CONFIG["web"]
LOW, HIGH = LIMITS["ratio_range"]
Ratio = Annotated[float, Field(ge=LOW, le=HIGH)]
# Giọng đứng đầu là mặc định.
VOICES = {"tu_hoc": ("Tự huấn luyện (pitch + LPC)", synthesize),
          "co_san": ("Mạng có sẵn, dựng lại bằng pitch + LPC", natural.synthesize)}

app = FastAPI(title="Xử lý tiếng nói")
decoding = threading.Lock()  # các mô hình không dùng chung giữa các luồng được
recognizer = lru_cache(maxsize=1)(Recognizer)


def read_audio(file: UploadFile, rate: int):
    limit = LIMITS["max_upload_mb"]
    data = file.file.read(limit * 2**20 + 1)
    if len(data) > limit * 2**20:
        raise HTTPException(413, f"Tệp lớn hơn {limit} MB")
    try:
        signal = audio.load(data, rate)
    except audio.UnreadableAudio as error:
        raise HTTPException(415, str(error))
    if len(signal) > LIMITS["max_seconds"] * rate:
        raise HTTPException(413, f"Bản ghi dài hơn {LIMITS['max_seconds']} giây")
    if not len(signal) or np.abs(signal).max() < LIMITS["min_peak"]:
        raise HTTPException(422, "Bản ghi im lặng. Hãy kiểm tra micro rồi thử lại.")
    return signal


def wav_response(signal) -> Response:
    buffer = io.BytesIO()
    audio.save(buffer, signal, lpc.RATE)
    return Response(buffer.getvalue(), media_type="audio/wav")


@app.exception_handler(ModelUnavailable)
def model_unavailable(_: Request, error: ModelUnavailable) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/options")
def options() -> dict:
    """Những gì giao diện cần biết, để trang web không phải chép lại cấu hình."""
    return {"commands": CONFIG["asr"]["commands"]["phrases"],
            "voices": {key: label for key, (label, _) in VOICES.items()},
            "sounds": {group: list(names.values()) for group, names in GROUPS.items()},
            "ratio_range": [LOW, HIGH],
            "record_seconds": LIMITS["record_seconds"],
            "max_characters": LIMITS["max_characters"]}


@app.post("/api/recognize")
def recognize(file: UploadFile) -> dict:
    """`hmm`, `command`: HMM tự huấn luyện, câu tự do và lệnh. `neural`: mạng có sẵn để đối chiếu."""
    signal = read_audio(file, speech.RATE)
    narrow = audio.resample(signal, speech.RATE, ASR_RATE)
    with decoding:
        return {"hmm": recognizer().transcribe(narrow), "command": recognizer().command(narrow),
                "neural": speech.transcribe(signal)}


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=LIMITS["max_characters"])
    voice: str = next(iter(VOICES))
    speed: Ratio = 1.0
    pitch: Ratio = 1.0


@app.post("/api/synthesize")
def speak(body: SpeechRequest) -> Response:
    if body.voice not in VOICES:
        raise HTTPException(422, "Không có giọng này")
    try:
        with decoding:
            return wav_response(VOICES[body.voice][1](body.text, body.speed, body.pitch))
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/api/vocode")
def vocode(file: UploadFile, pitch: Ratio = 1.0, speed: Ratio = 1.0) -> Response:
    return wav_response(convert(read_audio(file, lpc.RATE), pitch, speed))


@app.post("/api/classify")
def classify(file: UploadFile) -> dict:
    """Bộ phân loại chỉ biết động vật và nhiễu, nên `speech` báo riêng khi nghe ra lời nói."""
    signal = read_audio(file, sound.RATE)
    try:
        result = sound.classify(signal)
    except ValueError as error:
        raise HTTPException(422, str(error))
    with decoding:
        spoken = speech.sounds_like_speech(audio.resample(signal, sound.RATE, speech.RATE))
    return result | {"speech": spoken}
