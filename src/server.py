"""
src/server.py — FastAPI inference server.
Loads model once at startup, serves predictions via HTTP.

Usage:
    python -m src.server
    # → API at http://localhost:8000
    # → Docs at http://localhost:8000/docs
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import yaml

from .inference import IDCardOCR

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

app = FastAPI(
    title="Khmer ID OCR — Local Model",
    description="100% local, no external API. Fine-tuned TrOCR on Cambodian ID cards.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
ocr: IDCardOCR = None

@app.on_event("startup")
async def startup():
    global ocr
    ocr = IDCardOCR()
    print("✓ Model loaded and ready.")


@app.get("/health")
async def health():
    return {"status": "ok", "model": "local-trocr-khmer-id"}


@app.post("/api/ocr")
async def run_ocr(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Must be an image file (jpg, png, webp)")

    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(400, "Image too large — max 15 MB")

    try:
        result = ocr.predict(data)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(500, f"OCR failed: {str(e)}")


if __name__ == "__main__":
    srv = CFG["server"]
    uvicorn.run("src.server:app", host=srv["host"], port=srv["port"], reload=False)
