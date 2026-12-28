"""Giao diện web cho ba chức năng.

    uvicorn xltn.web.app:app --port 8000
"""
from __future__ import annotations

import io
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

import soundfile as sf
from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import audio
from ..asr.commands import COMMANDS
from ..asr.commands import RATE as ASR_RATE
from ..asr.recognize import Recognizer
from ..sound import classify as sound
from ..tts import lpc
from ..tts.synthesize import VOICES, synthesize
from ..tts.vocoder import convert

MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 30

app = FastAPI(title="Xử lý tiếng nói")
decoding = threading.Lock()  # bộ giải mã PocketSphinx không dùng chung giữa các luồng được
recognizer = lru_cache(maxsize=1)(Recognizer)


def read_audio(file: UploadFile, rate: int):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Tệp lớn hơn 10 MB")
    try:
        if sf.info(io.BytesIO(data)).duration > MAX_SECONDS:
            raise HTTPException(413, f"Bản ghi dài hơn {MAX_SECONDS} giây")
        return audio.load(data, rate)
    except sf.LibsndfileError:
        raise HTTPException(415, "Không đọc được tệp. Hãy dùng WAV, FLAC, OGG hoặc MP3")


def wav_response(signal) -> Response:
    buffer = io.BytesIO()
    audio.save(buffer, signal, lpc.RATE)
    return Response(buffer.getvalue(), media_type="audio/wav")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/commands")
def commands() -> list[str]:
    return list(COMMANDS.values())


@app.post("/api/recognize")
def recognize(file: UploadFile) -> dict:
    signal = read_audio(file, ASR_RATE)
    with decoding:
        result = recognizer().recognize(signal)
    return {"text": result.text, "free_text": result.free_text, "accepted": result.accepted}


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    voice: Literal["nam", "nu"] = "nam"
    speed: float = Field(1.0, ge=0.5, le=2.0)


@app.post("/api/synthesize")
def speak(speech: Speech) -> Response:
    try:
        return wav_response(synthesize(speech.text, VOICES[speech.voice], speech.speed))
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/api/vocode")
def vocode(file: UploadFile, pitch: float = 1.0, speed: float = 1.0) -> Response:
    if not (0.5 <= pitch <= 2 and 0.5 <= speed <= 2):
        raise HTTPException(422, "pitch và speed phải trong khoảng 0.5 đến 2")
    return wav_response(convert(read_audio(file, lpc.RATE), pitch, speed))


@app.post("/api/classify")
def classify(file: UploadFile) -> dict:
    try:
        return sound.classify(read_audio(file, sound.RATE))
    except ValueError as error:
        raise HTTPException(422, str(error))
