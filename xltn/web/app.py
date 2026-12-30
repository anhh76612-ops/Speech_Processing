"""Giao diện web cho ba chức năng.

    uvicorn xltn.web.app:app --port 8000
"""
from __future__ import annotations

import asyncio
import io
import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import audio
from ..asr import speech
from ..asr.features import RATE as ASR_RATE
from ..asr.recognize import Recognizer
from ..config import CONFIG, RESULTS
from ..pretrained import FOLDER, MODELS, ModelUnavailable
from ..sound import birds, classify as sound, respiratory, yamnet
from ..sound.labels import GROUPS
from ..tts import lpc, natural
from ..tts.synthesize import synthesize
from ..tts.vocoder import convert

LIMITS = CONFIG["web"]
DETECTOR = CONFIG["speech_detector"]
LOW, HIGH = LIMITS["ratio_range"]
Ratio = Annotated[float, Field(ge=LOW, le=HIGH)]
# Giọng đứng đầu là mặc định.
VOICES = {"tu_hoc": ("Tự huấn luyện (pitch + LPC)", synthesize),
          "co_san": ("Mạng có sẵn, dựng lại bằng pitch + LPC", natural.synthesize)}

HERE = Path(__file__).parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    if (FOLDER / MODELS["asr"][1]).is_dir():
        await asyncio.to_thread(speech.warm_live)
    yield


app = FastAPI(title="Xử lý tiếng nói", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
decoding = threading.Lock()  # các mô hình không dùng chung giữa các luồng được
recognizer = lru_cache(maxsize=1)(Recognizer)


def read_audio(file: UploadFile, rate: int):
    signal, original = read_original(file)
    return audio.resample(signal, original, rate)


def read_original(file: UploadFile) -> tuple[np.ndarray, int]:
    limit = LIMITS["max_upload_mb"]
    data = file.file.read(limit * 2**20 + 1)
    if len(data) > limit * 2**20:
        raise HTTPException(413, f"Tệp lớn hơn {limit} MB")
    try:
        signal, rate = audio.decode(data)
    except audio.UnreadableAudio as error:
        raise HTTPException(415, str(error))
    if len(signal) > LIMITS["max_seconds"] * rate:
        raise HTTPException(413, f"Bản ghi dài hơn {LIMITS['max_seconds']} giây")
    if not np.isfinite(signal).all():
        raise HTTPException(422, "Tín hiệu âm thanh không hợp lệ")
    if not len(signal) or np.abs(signal).max() < LIMITS["min_peak"]:
        raise HTTPException(422, "Bản ghi im lặng. Hãy kiểm tra micro rồi thử lại.")
    return signal, rate


def wav_response(signal) -> Response:
    buffer = io.BytesIO()
    audio.save(buffer, signal, lpc.RATE)
    return Response(buffer.getvalue(), media_type="audio/wav")


@app.exception_handler(ModelUnavailable)
def model_unavailable(_: Request, error: ModelUnavailable) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.get("/api/options")
def options() -> dict:
    """Những gì giao diện cần biết, để trang web không phải chép lại cấu hình.

    `wer`: tỷ lệ từ sai của Zipformer trên bản ghi giọng thật.
    """
    return {"commands": CONFIG["asr"]["commands"]["phrases"],
            "voices": {key: label for key, (label, _) in VOICES.items()},
            "sounds": {group: list(names.values()) for group, names in GROUPS.items()},
            "ratio_range": [LOW, HIGH],
            "record_seconds": LIMITS["record_seconds"],
            "max_characters": LIMITS["max_characters"],
            "wer": json.loads((RESULTS / "tts.json").read_text())["recording"]}


@app.post("/api/recognize")
def recognize(file: UploadFile, hmm_only: bool = False) -> dict:
    """`hmm`, `command`: HMM tự huấn luyện, câu tự do và lệnh. `neural`: mạng có sẵn để đối chiếu."""
    signal = read_audio(file, speech.RATE)
    narrow = audio.resample(signal, speech.RATE, ASR_RATE)
    with decoding:
        result = {"hmm": recognizer().transcribe(narrow), "command": recognizer().command(narrow)}
        if not hmm_only:
            result["neural"] = speech.transcribe(signal)
        return result


@app.post("/api/recognize/preview")
def recognize_preview(file: UploadFile) -> dict[str, str]:
    signal = read_audio(file, speech.RATE)
    with decoding:
        return {"text": speech.transcribe(signal)}


class LiveRecording:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[tuple[bytes, bool]] = asyncio.Queue(maxsize=12)
        self.samples = 0
        self.rate = 0
        self.closed = False


# GET và POST của một phiên cần đến cùng tiến trình uvicorn.
recordings: dict[str, LiveRecording] = {}


@app.get("/api/recognize/live")
def live_events() -> StreamingResponse:
    async def events():
        key = secrets.token_urlsafe()
        recording = recordings[key] = LiveRecording()
        transcript = speech.LiveTranscript()
        text = ""
        try:
            yield f"event: ready\ndata: {json.dumps(key)}\n\n"
            while True:
                data, final = await asyncio.wait_for(recording.queue.get(), 10)
                parts = [data]
                while not final and not recording.queue.empty():
                    data, final = recording.queue.get_nowait()
                    parts.append(data)
                if any(parts):
                    samples = np.frombuffer(b"".join(parts), dtype="<i2").astype(np.float32) / 32768
                    samples = audio.resample(samples, recording.rate, speech.RATE)
                    text = await asyncio.to_thread(transcript.update, samples, final)
                event = "final" if final else "partial"
                yield f"event: {event}\ndata: {json.dumps(text, ensure_ascii=False)}\n\n"
                if final:
                    return
        except (TimeoutError, ModelUnavailable):
            return
        finally:
            recordings.pop(key, None)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/recognize/live", status_code=204)
async def live_audio(request: Request, x_recording: Annotated[str, Header()],
                     rate: int = 16000, final: bool = False) -> Response:
    recording = recordings.get(x_recording)
    if recording is None or recording.closed:
        raise HTTPException(404, "Phiên ghi đã đóng")
    if rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000):
        raise HTTPException(422, "Tần số lấy mẫu không hỗ trợ")
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > rate * 2:
            raise HTTPException(413, "Mỗi đoạn tối đa một giây")
        data.extend(block)
    if len(data) % 2 or (not final and len(data) < rate // 5):
        raise HTTPException(422, "Cần âm thanh PCM 16 bit từ 100 ms")
    if recording.closed or recording.rate not in (0, rate):
        raise HTTPException(409, "Phiên đã kết thúc hoặc tần số lấy mẫu thay đổi")
    if recording.samples + len(data) // 2 > (LIMITS["record_seconds"] + 1) * rate:
        raise HTTPException(413, "Bản ghi quá dài")
    if recording.queue.full():
        raise HTTPException(429, "Không xử lý kịp âm thanh")
    recording.queue.put_nowait((bytes(data), final))
    recording.samples += len(data) // 2
    recording.rate = rate
    recording.closed = final
    return Response(status_code=204)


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


def is_speech(heard: speech.Heard, sound_score: float, wide: np.ndarray) -> bool:
    """Có phải tiếng người nói không. `sound_score`: bộ phân loại âm thanh chắc tới đâu về loại tiếng khác."""
    if heard.words >= DETECTOR["clear_words"]:
        return True
    if heard.words >= 2:
        return sound_score < DETECTOR["few_words_below"]
    return (heard.words == 1 and sound_score < DETECTOR["command_below"]
            and bool(recognizer().command(audio.resample(wide, speech.RATE, ASR_RATE))))


@app.post("/api/analyze")
def analyze(file: UploadFile) -> dict:
    """Phân tích đồng thời trên cùng trục thời gian, kể cả khi có lời nói."""
    original, rate = read_original(file)
    wide = audio.resample(original, rate, speech.RATE)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            routing = pool.submit(yamnet.detect, wide)
            general = sound.classify(audio.resample(original, rate, sound.RATE))
            with decoding:
                heard = speech.listen(wide)
                narrow = audio.resample(wide, speech.RATE, ASR_RATE)
                recognized = {"neural": heard.text, "hmm": recognizer().transcribe(narrow),
                              "command": recognizer().command(narrow)}
                spoken = is_speech(heard, general["score"], wide)
            events, suggestions = routing.result()
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    spoken = spoken or any(event["key"] == "speech" for event in events)
    result = {"duration": len(original) / rate, "events": events, "general": general, "suggestions": suggestions,
              "recognized": recognized if spoken else None, "birds": []}
    if any(event["key"] == "bird" for event in events):
        try:
            result["birds"] = identify_birds(audio.resample(original, rate, birds.RATE), events)
        except (ModelUnavailable, ValueError) as error:
            result["warning"] = str(error)
    return result


def identify_birds(signal: np.ndarray, events: list[yamnet.Event]) -> list[dict]:
    # Giữ đủ ngữ cảnh cho một cửa sổ chim, kể cả ở cuối bản ghi.
    window = round(birds.SETTINGS["clip_seconds"] * birds.RATE)
    detected = []
    for event in events:
        if event["key"] != "bird":
            continue
        start = round(event["start"] * birds.RATE)
        end = round(event["end"] * birds.RATE)
        start = max(0, min(start, len(signal) - window))
        clip = signal[start:max(end, start + window)]
        for item in birds.classify(clip)["detected"]:
            detected.append(item | {"peak_seconds": round(start / birds.RATE + item["peak_seconds"], 2),
                                    "start": event["start"], "end": event["end"]})
    return detected


@app.post("/api/classify")
def classify(file: UploadFile) -> dict:
    """Loại âm thanh, và `shares`: phần trăm giọng nói, nhiễu nền, động vật trong bản ghi.

    Bộ phân loại chỉ biết động vật và nhiễu, nên phần giọng nói do mạng nhận dạng ước lượng.
    Khi có người nói thì loại âm thanh được xét trên những đoạn không có lời.
    """
    signal = read_audio(file, sound.RATE)
    wide = audio.resample(signal, sound.RATE, speech.RATE)
    try:
        result = sound.classify(signal)
        with decoding:
            heard = speech.listen(wide)
            spoken = is_speech(heard, result["score"], wide)
        voice = round(100 * heard.share) if spoken else 0
        if spoken and voice < 100:
            rest = signal[~heard.spoken[np.minimum(np.arange(len(signal)) * 100 // sound.RATE, len(heard.spoken) - 1)]]
            if len(rest) >= LIMITS["min_noise_seconds"] * sound.RATE and np.abs(rest).max() >= LIMITS["min_peak"]:
                result = sound.classify(rest)
    except ValueError as error:
        raise HTTPException(422, str(error))
    animal = round((100 - voice) * result.pop("animal"))
    suggestions = []
    top_candidates = set(result.get("candidates", []))
    if top_candidates & {"ho", "hơi thở", "hắt hơi", "ngáy"}:
        suggestions.append("respiratory")
    if top_candidates & {"chim hót", "quạ"}:
        suggestions.append("bird")
    return result | {"speech": spoken,
                     "suggestions": suggestions,
                     "shares": {"voice": voice, "noise": 100 - voice - animal, "animal": animal}}


@app.post("/api/classify/respiratory")
def classify_respiratory(file: UploadFile) -> dict:
    """Sàng lọc dấu hiệu bất thường hô hấp ở 16 kHz (độc lập với bộ phân loại ESC-50)."""
    signal = read_audio(file, respiratory.RATE)
    try:
        return respiratory.classify(signal)
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/api/classify/bird")
def classify_bird(file: UploadFile) -> dict:
    """Phân loại loài chim ở 32 kHz (giữ nguyên phổ tần số cao đến 16 kHz)."""
    signal = read_audio(file, birds.RATE)
    try:
        return birds.classify(signal)
    except ValueError as error:
        raise HTTPException(422, str(error))
