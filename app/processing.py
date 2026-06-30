#!/usr/bin/env python3
"""
app/processing.py
Owns the RealESRGAN upsampler lifecycle and all image pre-processing logic.
Mirrors the SAM 2 predictor pattern in main.py — the model is loaded once
and lives in either GPU VRAM or CPU RAM depending on the active mode.
"""

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Try importing RealESRGAN — graceful failure if not installed
# ---------------------------------------------------------------------------
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    _ESRGAN_AVAILABLE = True
except ImportError:
    _ESRGAN_AVAILABLE = False
    print(
        "[Processor] WARNING: Real-ESRGAN is not installed.\n"
        "Upscaling will be skipped. Install with: pip install realesrgan basicsr",
        file=sys.stderr,
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ESRGAN_WEIGHTS  = "weights/RealESRGAN_x4plus_anime_6B.pth"
ESRGAN_TILE     = 256
ESRGAN_TILE_PAD = 10
ESRGAN_OUTSCALE = 4.0
TARGET_WIDTH    = 2048

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
upsampler: Optional[object] = None
_upsampler_on_gpu: bool = False


# ---------------------------------------------------------------------------
# Model lifecycle
# ---------------------------------------------------------------------------
def init_upsampler() -> None:
    """
    Build the RealESRGAN model and load weights onto CPU.
    Call load_upsampler_to_gpu() to move it to VRAM.
    """
    global upsampler, _upsampler_on_gpu
    if not _ESRGAN_AVAILABLE:
        print("[Processor] Skipping RealESRGAN init — not installed.")
        return
    if not Path(ESRGAN_WEIGHTS).exists():
        print(
            f"[Processor] WARNING: RealESRGAN weights not found at '{ESRGAN_WEIGHTS}'. "
            "Upscaling disabled.",
            file=sys.stderr,
        )
        return
    print("[Processor] Initialising RealESRGAN model on CPU...")
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=6, num_grow_ch=32, scale=4,
    )
    upsampler = RealESRGANer(
        scale=4,
        model_path=ESRGAN_WEIGHTS,
        model=model,
        tile=ESRGAN_TILE,
        tile_pad=ESRGAN_TILE_PAD,
        pre_pad=0,
        half=False,
        device=torch.device("cpu"),
    )
    _upsampler_on_gpu = False
    print("[Processor] RealESRGAN ready on CPU (parked).")


def load_upsampler_to_gpu() -> None:
    """Move RealESRGAN from CPU RAM to GPU VRAM."""
    global upsampler, _upsampler_on_gpu
    if upsampler is None or _upsampler_on_gpu:
        return
    print("[Processor] Moving RealESRGAN -> GPU...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    upsampler.device = device
    upsampler.model = upsampler.model.to(device)
    if device.type == "cuda":
        upsampler.half = True
        upsampler.model = upsampler.model.half()
    _upsampler_on_gpu = True
    print(f"[Processor] RealESRGAN active on {device.type.upper()}.")


def offload_upsampler_to_cpu() -> None:
    """Move RealESRGAN back to CPU RAM and free VRAM."""
    global upsampler, _upsampler_on_gpu
    if upsampler is None or not _upsampler_on_gpu:
        return
    print("[Processor] Offloading RealESRGAN -> CPU...")
    upsampler.model = upsampler.model.float().cpu()
    upsampler.device = torch.device("cpu")
    upsampler.half = False
    torch.cuda.empty_cache()
    _upsampler_on_gpu = False
    print("[Processor] RealESRGAN parked on CPU. VRAM freed.")


def is_upsampler_ready() -> bool:
    """True if upsampler is initialised (may be on CPU or GPU)."""
    return upsampler is not None


# ---------------------------------------------------------------------------
# Image cleaning functions  (ported from clean_lines.py)
# ---------------------------------------------------------------------------
def _adjust_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255 for i in range(256)
    ]).astype("uint8")
    return cv2.LUT(image, table)


def clean_grayscale(
    img: np.ndarray,
    bilateral_d: int = 5,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Contrast-stretch + bilateral smooth, preserving anti-aliased gray tones."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    if bilateral_d > 0:
        gray = cv2.bilateralFilter(gray, bilateral_d, sigma_color, sigma_space)
    if gamma != 1.0:
        gray = _adjust_gamma(gray, gamma)
    min_val, max_val = np.percentile(gray, (2, 98))
    if max_val <= min_val:
        max_val = min_val + 1
    stretched = np.clip(
        (gray.astype(np.float32) - min_val) * (255.0 / (max_val - min_val)),
        0, 255,
    ).astype(np.uint8)
    return stretched


def clean_binary(
    img: np.ndarray,
    bilateral_d: int = 5,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    block_size: int = 15,
    c_val: float = 10.0,
) -> np.ndarray:
    """Adaptive threshold binarisation — pure black-and-white output."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    if bilateral_d > 0:
        gray = cv2.bilateralFilter(gray, bilateral_d, sigma_color, sigma_space)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_val,
    )
    return binary


def _resize_to_width(img: np.ndarray, target_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == target_width:
        return img
    target_height = int(target_width * (h / w))
    return cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------------------
# Full pipeline:  raw image -> clean -> upscale -> save -> delete raw
# ---------------------------------------------------------------------------
def run_pipeline(
    raw_path: Path,
    output_dir: Path,
    clean_mode: str = "binary",
    delete_raw: bool = True,
) -> dict:
    """
    Execute the full pre-processing pipeline on a single raw image file.

    Steps:
        1. Read image from disk
        2. Clean: binary adaptive threshold OR grayscale contrast-stretch
        3. Upscale 4x with RealESRGAN (only if model is on GPU)
        4. Resize final output to TARGET_WIDTH (2048 px)
        5. Save to output_dir
        6. Delete the raw source file

    Returns a stats dict: { output_path, stem, original_size, final_size,
                             elapsed_s, upscaled, clean_mode }
    """
    t0 = time.time()

    # 1. Read
    img_bgr = cv2.imread(str(raw_path))
    if img_bgr is None:
        raise RuntimeError(f"Could not decode image: {raw_path}")
    orig_h, orig_w = img_bgr.shape[:2]
    print(f"[Processor] Read '{raw_path.name}' ({orig_w}x{orig_h})")

    # 2. Clean
    if clean_mode == "grayscale":
        cleaned = clean_grayscale(img_bgr)
        print("[Processor] Cleaned (GRAYSCALE mode)")
    else:
        cleaned = clean_binary(img_bgr)
        print("[Processor] Cleaned (BINARY mode)")

    # Ensure 3-channel BGR for ESRGAN
    if len(cleaned.shape) == 2:
        cleaned_bgr = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
    else:
        cleaned_bgr = cleaned

    # 3. Upscale
    upscaled = False
    if upsampler is not None and _upsampler_on_gpu:
        print(f"[Processor] Upscaling with RealESRGAN (tile={ESRGAN_TILE})...")
        try:
            output_img, _ = upsampler.enhance(cleaned_bgr, outscale=ESRGAN_OUTSCALE)
            output_img = _resize_to_width(output_img, TARGET_WIDTH)
            upscaled = True
            print(f"[Processor] Upscaled -> {output_img.shape[1]}x{output_img.shape[0]}")
        except Exception as exc:
            print(f"[Processor] WARNING: Upscaling failed ({exc}). Saving cleaned image only.")
            output_img = cleaned_bgr
    else:
        print("[Processor] RealESRGAN not on GPU — saving cleaned image only.")
        output_img = cleaned_bgr

    # 4. Save
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem
    tag = "_cleaned_upscaled" if upscaled else "_cleaned"
    out_path = output_dir / f"{stem}{tag}.png"
    counter = 1
    while out_path.exists():
        out_path = output_dir / f"{stem}{tag}_{counter}.png"
        counter += 1

    cv2.imwrite(str(out_path), output_img)
    final_h, final_w = output_img.shape[:2]
    print(f"[Processor] Saved -> '{out_path}' ({final_w}x{final_h})")

    # 5. Delete raw
    if delete_raw:
        try:
            raw_path.unlink()
            print(f"[Processor] Deleted raw: '{raw_path}'")
        except Exception as exc:
            print(f"[Processor] WARNING: Could not delete raw file: {exc}")

    elapsed = round(time.time() - t0, 2)
    print(f"[Processor] Pipeline complete in {elapsed}s")

    return {
        "output_path": str(out_path),
        "stem": stem,
        "original_size": f"{orig_w}x{orig_h}",
        "final_size": f"{final_w}x{final_h}",
        "elapsed_s": elapsed,
        "upscaled": upscaled,
        "clean_mode": clean_mode,
    }
