"""
Web demo: classify a Khmer voice command with the classical SVM and the
quantum VQC side by side.

Run from the project root:
    uv run python -m web.server
then open http://127.0.0.1:8000
"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from web.service import DemoService

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

print("Loading models...", flush=True)
service = DemoService()
INFO = service.info()
print(f"Ready. Held-out speaker: {service.test_speaker}", flush=True)

app = FastAPI(title="Khmer Voice Commands")


@app.middleware("http")
async def revalidate_static(request, call_next):
    # Make the browser re-check page files on every load, so an edited
    # app.js never runs against a newer index.html (or the other way round).
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


class SampleRequest(BaseModel):
    filename: str


@app.get("/api/info")
def info() -> dict:
    return INFO


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(422, "The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 5 MB.")
    try:
        return service.predict(io.BytesIO(data))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:  # unreadable audio
        raise HTTPException(422, "Could not read this audio. Upload a WAV file.") from error


@app.post("/api/predict-sample")
def predict_sample(request: SampleRequest) -> dict:
    try:
        path, label = service.sample_path(request.filename)
    except KeyError:
        raise HTTPException(404, "Unknown sample.") from None
    result = service.predict(path, speaker=service.test_speaker)
    return result | {"true_label": label, "filename": request.filename}


@app.get("/api/sample-audio/{filename}")
def sample_audio(filename: str) -> FileResponse:
    try:
        path, _ = service.sample_path(filename)
    except KeyError:
        raise HTTPException(404, "Unknown sample.") from None
    return FileResponse(path, media_type="audio/wav")


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def index() -> HTMLResponse:
    # Add each file's change time to its URL (app.js?v=...), so after an
    # edit the browser must download the new file instead of a cached one.
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "app.css"):
        version = int((STATIC_DIR / name).stat().st_mtime)
        html = html.replace(f'"{name}"', f'"{name}?v={version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.exception_handler(HTTPException)
async def http_error(_, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
