"""Giao diện web cho ba chức năng.

    uvicorn xltn.web.app:app --port 8000
"""
from __future__ import annotations

import io
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import audio
from ..asr import speech
from ..asr.commands import COMMANDS
from ..asr.commands import RATE as ASR_RATE
from ..asr.recognize import Recognizer
from ..pretrained import ModelUnavailable
from ..sound import classify as sound
from ..tts import lpc, natural
from ..tts.synthesize import VOICES, synthesize
from ..tts.vocoder import convert

MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 120
MIN_PEAK = 0.005

app = FastAPI(title="Xử lý tiếng nói")
decoding = threading.Lock()  # các mô hình không dùng chung giữa các luồng được
recognizer = lru_cache(maxsize=1)(Recognizer)


def read_audio(file: UploadFile, rate: int):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Tệp lớn hơn 10 MB")
    try:
        signal = audio.load(data, rate)
    except audio.UnreadableAudio as error:
        raise HTTPException(415, str(error))
    if len(signal) > MAX_SECONDS * rate:
        raise HTTPException(413, f"Bản ghi dài hơn {MAX_SECONDS // 60} phút")
    if not len(signal) or np.abs(signal).max() < MIN_PEAK:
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


@app.get("/api/commands")
def commands() -> list[str]:
    return list(COMMANDS.values())


@app.post("/api/recognize")
def recognize(file: UploadFile) -> dict:
    """`text`: câu nói tự do (mạng nơ-ron). `command`: lệnh theo mô hình HMM, rỗng nếu không khớp."""
    signal = read_audio(file, speech.RATE)
    with decoding:
        command = recognizer().recognize(audio.resample(signal, speech.RATE, ASR_RATE)).text
        return {"text": speech.transcribe(signal), "command": command}


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    voice: Literal["tu_nhien", "nam", "nu"] = "tu_nhien"
    speed: float = Field(1.0, ge=0.5, le=2.0)


@app.post("/api/synthesize")
def speak(body: SpeechRequest) -> Response:
    try:
        if body.voice == "tu_nhien":
            with decoding:
                return wav_response(natural.synthesize(body.text, body.speed))
        return wav_response(synthesize(body.text, VOICES[body.voice], body.speed))
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/api/vocode")
def vocode(file: UploadFile, pitch: float = 1.0, speed: float = 1.0) -> Response:
    if not (0.5 <= pitch <= 2 and 0.5 <= speed <= 2):
        raise HTTPException(422, "pitch và speed phải trong khoảng 0.5 đến 2")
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
