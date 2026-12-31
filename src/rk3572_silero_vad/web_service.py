import io
import threading
import time
import wave
from contextlib import asynccontextmanager

import uvicorn
from assets import prepare, session
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from inference import predict

lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    folder = prepare()
    with session(folder, "silero") as infer:
        app.state.folder = folder
        app.state.infer = infer
        yield


app = FastAPI(title="Silero VAD", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse("web/index.html")


@app.get("/style.css")
def css():
    return FileResponse("web/style.css")


@app.get("/audio.js")
def js():
    return FileResponse("web/audio.js")


@app.get("/api/health")
def health():
    return dict(status="ok", model="silero-vad", accelerator="rk3572")


@app.post("/api/models/silero-vad/predict")
@app.post("/api/predict")
def run(file: UploadFile):
    data = file.file.read(2000001)
    if len(data) > 2000000:
        raise HTTPException(413, "Maximum upload is 2 MB")
    with lock:
        start = time.perf_counter()
        try:
            result = predict(io.BytesIO(data), app.state.infer, app.state.folder)
        except (ValueError, EOFError, wave.Error) as e:
            raise HTTPException(400, str(e) or "Invalid input")
        return dict(
            result=result,
            inference_time_ms=round((time.perf_counter() - start) * 1000, 2),
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
