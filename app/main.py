#!/usr/bin/env python3
"""
app/main.py
FastAPI server providing a visual web UI for SAM 2 interactive segmentation.
The SAM 2 model is loaded ONCE on startup and stays hot in GPU VRAM for
near-instant inference on every click — no reloading between requests.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
Then open: http://localhost:8000
"""

import base64
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print(
        "[SAM Server] Error: SAM 2 is not installed.\n"
        "Run: cd sam2 && pip install -e .",
        file=sys.stderr,
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH   = "weights/sam2_hiera_small.pt"
MODEL_CONFIG = "sam2_hiera_s.yaml"
SERVE_DIRS   = ["inputs", "outputs"]
IMAGE_EXTS   = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# ---------------------------------------------------------------------------
# Global state  (populated once in lifespan startup)
# ---------------------------------------------------------------------------
predictor: Optional[SAM2ImagePredictor] = None
device: str = "cpu"

# Image-embedding cache — avoids re-encoding the same image on each click
_cached_image_path: Optional[str] = None
_cached_image_size: Optional[tuple] = None   # (width, height)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def _load_model() -> None:
    global predictor, device

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAM Server] Loading SAM 2 on {device.upper()}...")

    if device == "cuda":
        # Enable TF32 and bfloat16 autocast for RTX 30xx speed gains
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True

    if not Path(MODEL_PATH).exists():
        print(
            f"[SAM Server] ERROR: Model weights not found at '{MODEL_PATH}'.\n"
            "Download with: wget -O weights/sam2_hiera_small.pt "
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
            file=sys.stderr,
        )
        sys.exit(1)

    sam2_model = build_sam2(MODEL_CONFIG, MODEL_PATH, device=device)
    predictor  = SAM2ImagePredictor(sam2_model)
    print(f"[SAM Server] Model loaded. Ready on {device.upper()}!")


# ---------------------------------------------------------------------------
# App lifespan (startup / shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="SAM 2 Segmentation Studio", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PointPrompt(BaseModel):
    x:     int
    y:     int
    label: int   # 1 = foreground,  0 = background


class SegmentRequest(BaseModel):
    image_path: str
    points:     List[PointPrompt]


# ---------------------------------------------------------------------------
# API Routes   (must be defined BEFORE the static-file mount)
# ---------------------------------------------------------------------------

@app.get("/api/images")
def list_images():
    """Returns all image files found in the configured serve directories."""
    images = []
    for folder in SERVE_DIRS:
        folder_path = Path(folder)
        if not folder_path.exists():
            continue
        for f in sorted(folder_path.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                images.append({"name": f.name, "path": str(f), "folder": folder})
    return {"images": images}


@app.get("/api/image")
def serve_image(path: str):
    """Serves an image file by its relative path (e.g. inputs/panel_cleaned.png)."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {path}")
    if file_path.suffix.lower() not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported file type.")
    return FileResponse(file_path)


@app.post("/api/segment")
def segment(req: SegmentRequest):
    """
    Runs SAM 2 interactive prediction given an image path and a list of
    {x, y, label} point prompts. Caches the image embedding so that
    additional clicks on the same image are near-instant.
    """
    global predictor, _cached_image_path, _cached_image_size

    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is still loading. Try again in a moment.")

    if not req.points:
        raise HTTPException(status_code=400, detail="At least one point prompt is required.")

    image_path = Path(req.image_path)
    if not image_path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {req.image_path}")

    with torch.inference_mode():
        # Only re-encode the image if it changed (expensive ~1-2 s on first call)
        if req.image_path != _cached_image_path:
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                raise HTTPException(status_code=422, detail="Failed to read image file.")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            h, w = image_rgb.shape[:2]
            print(f"[SAM Server] Encoding '{req.image_path}' ({w}×{h}) — first call, computing embeddings...")
            predictor.set_image(image_rgb)
            _cached_image_path = req.image_path
            _cached_image_size = (w, h)
        else:
            w, h = _cached_image_size
            print(f"[SAM Server] Using cached embedding for '{req.image_path}' — fast path!")

        coords = np.array([[p.x, p.y] for p in req.points], dtype=np.float32)
        labels = np.array([p.label for p in req.points], dtype=np.int32)

        # multimask_output=True returns 3 candidate masks; we pick the highest-scoring one
        masks, scores, _ = predictor.predict(
            point_coords=coords,
            point_labels=labels,
            multimask_output=True,
        )

    best_idx   = int(np.argmax(scores))
    best_mask  = masks[best_idx]
    best_score = float(scores[best_idx])

    print(f"[SAM Server] Done — mask #{best_idx}, score={best_score:.4f}")

    # Encode as binary PNG and return as base64
    binary_mask = (best_mask * 255).astype(np.uint8)
    _, buffer   = cv2.imencode(".png", binary_mask)
    mask_b64    = base64.b64encode(buffer.tobytes()).decode("utf-8")

    return {
        "mask_base64": mask_b64,
        "score":       round(best_score, 4),
        "mask_index":  best_idx,
        "width":       w,
        "height":      h,
    }


# ---------------------------------------------------------------------------
# Static UI — MUST be mounted LAST so API routes above take priority
# ---------------------------------------------------------------------------
static_path = Path("app/static")
if not static_path.exists():
    static_path.mkdir(parents=True, exist_ok=True)

app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
