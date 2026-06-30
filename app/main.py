#!/usr/bin/env python3
"""
app/main.py
FastAPI server — two-mode pipeline for the Comics-Reborn Segmentation Studio.

Modes
-----
  process  — RealESRGAN on GPU, SAM 2 parked on CPU.
             Upload raw panels, clean + upscale them, ready for segmentation.
  segment  — SAM 2 on GPU, RealESRGAN parked on CPU.
             Click-to-segment interactive session.

Only ONE model lives on GPU at a time. Switching modes triggers a swap that
takes a few seconds — a loading overlay in the UI covers this transition.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import base64
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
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

from app.processing import (
    init_upsampler,
    load_upsampler_to_gpu,
    offload_upsampler_to_cpu,
    is_upsampler_ready,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAM_MODEL_PATH   = "weights/sam2_hiera_large.pt"
SAM_MODEL_CONFIG = "sam2_hiera_l.yaml"
SERVE_DIRS       = ["inputs", "outputs"]
IMAGE_EXTS       = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RAW_DIR          = Path("inputs/raw")

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
predictor: Optional[SAM2ImagePredictor] = None
_sam_on_gpu: bool = False
_sam_model   = None          # raw nn.Module so we can move it

active_mode: str = "process"  # "process" | "segment"

# SAM image-embedding cache
_cached_image_path: Optional[str] = None
_cached_image_size: Optional[tuple] = None


# ---------------------------------------------------------------------------
# SAM 2 lifecycle helpers
# ---------------------------------------------------------------------------
def _init_sam_on_cpu() -> None:
    """Build SAM 2 and keep it on CPU until segment mode is activated."""
    global predictor, _sam_model, _sam_on_gpu

    cuda_ok = torch.cuda.is_available()
    print(f"[SAM Server] Initialising SAM 2 on CPU (CUDA available: {cuda_ok})...")

    if not Path(SAM_MODEL_PATH).exists():
        print(
            f"[SAM Server] ERROR: weights not found at '{SAM_MODEL_PATH}'.\n"
            "Download: wget -O weights/sam2_hiera_large.pt "
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
            file=sys.stderr,
        )
        sys.exit(1)

    # Build on CPU to avoid grabbing VRAM at startup
    sam2_model = build_sam2(SAM_MODEL_CONFIG, SAM_MODEL_PATH, device="cpu")
    _sam_model = sam2_model
    predictor  = SAM2ImagePredictor(sam2_model)
    _sam_on_gpu = False
    print("[SAM Server] SAM 2 ready on CPU (parked).")


def _load_sam_to_gpu() -> None:
    global predictor, _sam_model, _sam_on_gpu, _cached_image_path, _cached_image_size

    if _sam_on_gpu or _sam_model is None:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAM Server] Moving SAM 2 -> {device.upper()}...")

    if device == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _sam_model = _sam_model.to(device)
    predictor  = SAM2ImagePredictor(_sam_model)
    _sam_on_gpu = True

    # Invalidate embedding cache — model moved, so cached state is stale
    _cached_image_path = None
    _cached_image_size = None
    print(f"[SAM Server] SAM 2 active on {device.upper()}.")


def _offload_sam_to_cpu() -> None:
    global predictor, _sam_model, _sam_on_gpu, _cached_image_path, _cached_image_size

    if not _sam_on_gpu or _sam_model is None:
        return

    print("[SAM Server] Offloading SAM 2 -> CPU...")
    _sam_model = _sam_model.cpu()
    predictor  = SAM2ImagePredictor(_sam_model)
    torch.cuda.empty_cache()
    _sam_on_gpu = False

    # Invalidate embedding cache
    _cached_image_path = None
    _cached_image_size = None
    print("[SAM Server] SAM 2 parked on CPU. VRAM freed.")


# ---------------------------------------------------------------------------
# Mode switching (runs in a thread so it doesn't block the event loop)
# ---------------------------------------------------------------------------
def _do_mode_switch(target: str) -> None:
    """Synchronous model swap — called via asyncio.to_thread()."""
    global active_mode

    if target == "segment":
        offload_upsampler_to_cpu()
        _load_sam_to_gpu()
    elif target == "process":
        _offload_sam_to_cpu()
        load_upsampler_to_gpu()

    active_mode = target
    print(f"[Server] Mode switched -> {target.upper()}")


# ---------------------------------------------------------------------------
# App lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Boot order: init both models on CPU, then activate Process mode
    _init_sam_on_cpu()
    init_upsampler()

    # Pre-warm DINOv2 model on CPU to cache it at startup
    print("[Server] Pre-warming DINOv2 feature extractor...")
    from segment_character import get_dinov2_extractor
    try:
        get_dinov2_extractor("cpu")
    except Exception as e:
        print(f"[Server] Warning: Failed to pre-warm DINOv2: {e}")

    # Default startup mode = process (ESRGAN on GPU, SAM 2 parked)
    load_upsampler_to_gpu()

    yield  # server runs here

    # Cleanup on shutdown
    print("[Server] Shutting down...")


app = FastAPI(title="Comics-Reborn Studio", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PointPrompt(BaseModel):
    x:     int
    y:     int
    label: int  # 1 = foreground, 0 = background


class SegmentRequest(BaseModel):
    image_path: str
    points:     List[PointPrompt]


class SaveMaskRequest(BaseModel):
    image_path:  str
    mask_base64: str


class SetModeRequest(BaseModel):
    mode: Literal["process", "segment"]


class SegmentByReferenceRequest(BaseModel):
    image_path:      str
    reference_path:  str
    threshold:       Optional[float] = 0.4
    weight_semantic: Optional[float] = 0.6
    min_area:        Optional[int] = 1000


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/mode")
def get_mode():
    """Returns the currently active mode and which models are on GPU."""
    return {
        "mode":            active_mode,
        "sam_on_gpu":      _sam_on_gpu,
        "esrgan_on_gpu":   active_mode == "process" and is_upsampler_ready(),
        "esrgan_ready":    is_upsampler_ready(),
    }


@app.post("/api/set_mode")
async def set_mode(req: SetModeRequest):
    """
    Switch between 'process' and 'segment' modes.
    Triggers a model swap — takes 2-10 seconds. A loading overlay should
    cover the UI while this request is in flight.
    """
    if req.mode == active_mode:
        return {"mode": active_mode, "elapsed_ms": 0, "message": "Already in this mode."}

    t0 = time.time()
    await asyncio.to_thread(_do_mode_switch, req.mode)
    elapsed_ms = round((time.time() - t0) * 1000)

    return {
        "mode":       active_mode,
        "elapsed_ms": elapsed_ms,
        "message":    f"Switched to {active_mode} mode in {elapsed_ms}ms.",
    }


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
                # Skip files in the raw temp sub-directory
                if "raw" in f.parts:
                    continue
                images.append({"name": f.name, "path": str(f), "folder": folder})
    return {"images": images}


@app.get("/api/image")
def serve_image(path: str):
    """Serves an image file by its relative path."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {path}")
    if file_path.suffix.lower() not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported file type.")
    return FileResponse(file_path)


@app.post("/api/upload_reference")
async def upload_reference(file: UploadFile = File(...)):
    """Saves a character reference image upload to inputs/raw/ and returns the server path."""
    ext = Path(file.filename).suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Invalid image format.")
    
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ref_filename = f"ref_{int(time.time())}_{file.filename}"
    save_path = RAW_DIR / ref_filename
    try:
        with save_path.open("wb") as buf:
            import shutil
            shutil.copyfileobj(file.file, buf)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save reference: {exc}")
    
    return {"status": "success", "path": str(save_path)}


@app.post("/api/process")
async def process_image(
    file: UploadFile = File(...),
    clean_mode: str = Form("binary"),
):
    """
    Full pipeline endpoint (Process mode only):
      1. Save raw upload to inputs/raw/
      2. Clean (binary | grayscale)
      3. Upscale with RealESRGAN (if on GPU)
      4. Save result to outputs/
      5. Delete raw file
    """
    if active_mode != "process":
        raise HTTPException(
            status_code=409,
            detail="Switch to Process mode first before uploading images.",
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Invalid image format.")

    if clean_mode not in ("binary", "grayscale"):
        clean_mode = "binary"

    # Save raw file
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / file.filename
    try:
        with raw_path.open("wb") as buf:
            import shutil
            shutil.copyfileobj(file.file, buf)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    # Run pipeline in a background thread (avoids blocking the event loop)
    output_dir = Path("outputs")
    try:
        result = await asyncio.to_thread(
            run_pipeline, raw_path, output_dir, clean_mode, True
        )
    except Exception as exc:
        # Clean up the raw file if pipeline failed
        if raw_path.exists():
            raw_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}")

    return {
        "status":        "success",
        "name":          Path(result["output_path"]).name,
        "path":          result["output_path"],
        "folder":        "outputs",
        "original_size": result["original_size"],
        "final_size":    result["final_size"],
        "elapsed_s":     result["elapsed_s"],
        "upscaled":      result["upscaled"],
        "clean_mode":    result["clean_mode"],
    }


@app.post("/api/segment")
def segment(req: SegmentRequest):
    """
    SAM 2 interactive segmentation (Segment mode only).
    Caches the image embedding — fast on repeat clicks for the same image.
    """
    global _cached_image_path, _cached_image_size

    if active_mode != "segment":
        raise HTTPException(
            status_code=409,
            detail="Switch to Segment mode first before running segmentation.",
        )
    if predictor is None:
        raise HTTPException(status_code=503, detail="SAM 2 model not loaded.")
    if not req.points:
        raise HTTPException(status_code=400, detail="At least one point is required.")

    image_path = Path(req.image_path)
    if not image_path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {req.image_path}")

    with torch.inference_mode():
        if req.image_path != _cached_image_path:
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                raise HTTPException(status_code=422, detail="Failed to read image file.")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            h, w = image_rgb.shape[:2]
            print(f"[SAM Server] Encoding '{req.image_path}' ({w}x{h})...")
            predictor.set_image(image_rgb)
            _cached_image_path = req.image_path
            _cached_image_size = (w, h)
        else:
            w, h = _cached_image_size
            print(f"[SAM Server] Using cached embedding for '{req.image_path}'")

        coords  = np.array([[p.x, p.y] for p in req.points], dtype=np.float32)
        labels  = np.array([p.label for p in req.points], dtype=np.int32)

        # Single-mask mode for multi-point refinement, multi-mask for first click
        multimask_output = len(req.points) <= 1

        masks, scores, _ = predictor.predict(
            point_coords=coords,
            point_labels=labels,
            multimask_output=multimask_output,
        )

    best_idx   = int(np.argmax(scores))
    best_mask  = masks[best_idx]
    best_score = float(scores[best_idx])
    print(f"[SAM Server] Done — mask #{best_idx}, score={best_score:.4f}")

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


@app.post("/api/segment_by_reference")
async def segment_by_reference(req: SegmentByReferenceRequest):
    """
    Automatically segments the target character using a reference image.
    Triggers model mode switch to segment (SAM 2 on GPU) if not already active.
    """
    global active_mode, _sam_model

    # Auto-switch mode to segment if process mode is active
    if active_mode != "segment":
        print("[Server] Auto-switching to SEGMENT mode for reference segmentation...")
        await asyncio.to_thread(_do_mode_switch, "segment")

    if _sam_model is None:
        raise HTTPException(status_code=503, detail="SAM 2 model not loaded.")

    panel_path = Path(req.image_path)
    ref_path = Path(req.reference_path)
    if not panel_path.exists():
        raise HTTPException(status_code=404, detail=f"Panel image not found: {req.image_path}")
    if not ref_path.exists():
        raise HTTPException(status_code=404, detail=f"Reference image not found: {req.reference_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def run_matching_pipeline():
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from segment_character import extract_features

        # 1. Load images
        panel_bgr = cv2.imread(str(panel_path))
        if panel_bgr is None:
            raise ValueError(f"Could not read panel image at {panel_path}")
        panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        h, w = panel_rgb.shape[:2]

        ref_bgr = cv2.imread(str(ref_path))
        if ref_bgr is None:
            raise ValueError(f"Could not read reference image at {ref_path}")
        ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)

        # Check if the panel is grayscale (monochrome)
        is_grayscale = True
        if len(panel_bgr.shape) == 3 and panel_bgr.shape[2] == 3:
            diff_rg = np.abs(panel_bgr[:, :, 0].astype(np.int16) - panel_bgr[:, :, 1].astype(np.int16))
            diff_gb = np.abs(panel_bgr[:, :, 1].astype(np.int16) - panel_bgr[:, :, 2].astype(np.int16))
            if np.mean(diff_rg) > 3.0 or np.mean(diff_gb) > 3.0:
                is_grayscale = False

        weight_semantic_local = 1.0 if is_grayscale else req.weight_semantic
        if is_grayscale:
            print("[Server Matcher] Panel is grayscale. Forcing semantic match weight to 1.0.")

        # 2. Extract reference features
        ref_emb, ref_color = extract_features(ref_rgb, mask=None, device=device)
        if ref_emb is None:
            raise ValueError("Failed to extract features from reference image.")

        # 3. Generate candidate masks
        generator = SAM2AutomaticMaskGenerator(_sam_model)
        with torch.inference_mode():
            masks = generator.generate(panel_rgb)

        # 4. Score candidate masks
        scored_candidates = []
        for idx, mask_data in enumerate(masks):
            area = mask_data['area']
            if area < req.min_area:
                continue

            bool_mask = mask_data['segmentation']
            cand_emb, cand_color = extract_features(panel_rgb, mask=bool_mask, device=device)
            if cand_emb is None:
                continue

            sem_sim = np.dot(ref_emb, cand_emb)
            color_sim = cv2.compareHist(
                ref_color.astype(np.float32),
                cand_color.astype(np.float32),
                cv2.HISTCMP_CORREL
            )
            color_sim = max(0.0, (color_sim + 1.0) / 2.0)

            combined_score = (weight_semantic_local * sem_sim) + ((1.0 - weight_semantic_local) * color_sim)

            scored_candidates.append({
                'bbox': [float(coord) for coord in mask_data['bbox']],
                'score': float(combined_score),
                'mask': bool_mask,
                'sem_sim': float(sem_sim),
                'color_sim': float(color_sim)
            })

        if not scored_candidates:
            return None

        # Sort descending
        scored_candidates = sorted(scored_candidates, key=lambda x: x['score'], reverse=True)
        return scored_candidates[0], w, h

    try:
        result = await asyncio.to_thread(run_matching_pipeline)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Character matching pipeline failed: {exc}")

    if result is None:
        raise HTTPException(status_code=404, detail="No character matches found meeting the area constraint.")

    best_match, w, h = result
    
    # 5. Convert mask to base64
    binary_mask = (best_match['mask'] * 255).astype(np.uint8)
    _, buffer = cv2.imencode(".png", binary_mask)
    mask_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

    return {
        "mask_base64": mask_b64,
        "score":       round(best_match['score'], 4),
        "sem_sim":     round(best_match['sem_sim'], 4),
        "color_sim":   round(best_match['color_sim'], 4),
        "bbox":        best_match['bbox'],
        "width":       w,
        "height":      h,
        "message":     f"Character matched with score: {best_match['score']:.4f}"
    }


@app.post("/api/save_mask")
def save_mask(req: SaveMaskRequest):
    """
    Saves a base64-encoded mask PNG next to the source image on the server.
    Works in either mode.
    """
    if not req.mask_base64:
        raise HTTPException(status_code=400, detail="Mask data is empty.")

    try:
        image_path = Path(req.image_path)
        target_dir = image_path.parent if image_path.exists() else Path("outputs")
        base_name  = image_path.stem if image_path.exists() else "panel"

        target_dir.mkdir(exist_ok=True)
        mask_bytes = base64.b64decode(req.mask_base64)
        timestamp  = int(time.time())
        mask_filename = f"mask_{base_name}_{timestamp}.png"
        save_path = target_dir / mask_filename

        with open(save_path, "wb") as f:
            f.write(mask_bytes)

        return {
            "status":    "success",
            "filename":  mask_filename,
            "save_path": str(save_path),
            "directory": str(target_dir),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save mask: {exc}")


# ---------------------------------------------------------------------------
# Static UI  — MUST be mounted LAST
# ---------------------------------------------------------------------------
static_path = Path("app/static")
static_path.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
