#!/usr/bin/env python3
"""
upscale_lines.py
Upscales and sharpens cleaned line art to high resolution using Real-ESRGAN.
Designed to run efficiently under 6GB VRAM using tiled VAE/decoding.
"""

import argparse
import sys
import os
import cv2
import torch

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
except ImportError:
    print(
        "Error: Real-ESRGAN or BasicSR is not installed. "
        "Please install the packages in requirements.txt first.",
        file=sys.stderr
    )
    sys.exit(1)


def resize_to_width(img, target_width):
    """Resizes the upscaled image to a specific target width while preserving aspect ratio."""
    h, w = img.shape[:2]
    if w == target_width:
        return img
    aspect_ratio = h / w
    target_height = int(target_width * aspect_ratio)
    print(f"Resizing from {w}x{h} to target width {target_width}x{target_height}...")
    return cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)


def main():
    parser = argparse.ArgumentParser(
        description="Upscale and sharpen cleaned line art using Real-ESRGAN."
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Path to input cleaned line art"
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Path to save the upscaled line art"
    )
    parser.add_argument(
        "-m", "--model-path", required=True,
        help="Path to RealESRGAN_x4plus_anime_6B.pth weights file"
    )
    parser.add_argument(
        "-t", "--tile", type=int, default=256,
        help="Tile size for decoding (default: 256). Reduces VRAM usage. Use 0 for no tiling."
    )
    parser.add_argument(
        "--tile-pad", type=int, default=10,
        help="Padding between tiles to prevent seam artifacts (default: 10)."
    )
    parser.add_argument(
        "-s", "--outscale", type=float, default=4.0,
        help="Upscaling factor (default: 4.0)."
    )
    parser.add_argument(
        "--target-width", type=int, default=2048,
        help="Target width to resize output to (default: 2048). Pass 0 to keep the direct model output scale."
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Force run on CPU instead of GPU (CUDA)."
    )
    parser.add_argument(
        "--fp32", action="store_true", help="Force FP32 precision. Disables FP16 half-precision mode."
    )

    args = parser.parse_args()

    # Validate input exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # Validate model weights exist
    if not os.path.exists(args.model_path):
        print(f"Error: Model weights file not found at '{args.model_path}'.", file=sys.stderr)
        print("Please download RealESRGAN_x4plus_anime_6B.pth before running this script.", file=sys.stderr)
        sys.exit(1)

    # Choose device
    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
        half_precision = False
        print("Running on CPU.")
    else:
        device = torch.device("cuda")
        # Half precision is recommended for RTX 3060 / 6GB VRAM to optimize speed and memory
        half_precision = not args.fp32
        print(f"Running on GPU: {torch.cuda.get_device_name(0)}")
        print(f"FP16 Half-Precision: {half_precision}")

    # Set up model architecture
    # RealESRGAN_x4plus_anime_6B uses RRDBNet with 6 blocks (num_block=6)
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=6,
        num_grow_ch=32,
        scale=4
    )

    # Initialize RealESRGANer
    print("Initializing Real-ESRGAN upsampler...")
    upsampler = RealESRGANer(
        scale=4,
        model_path=args.model_path,
        model=model,
        tile=args.tile,
        tile_pad=args.tile_pad,
        pre_pad=0,
        half=half_precision,
        device=device
    )

    # Load input image
    img = cv2.imread(args.input, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error: Could not decode image from '{args.input}'.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded input image shape: {img.shape}")

    # Run upscaling
    print("Processing upscaling (this may take several seconds)...")
    try:
        # outscale controls the final output scaling.
        output, _ = upsampler.enhance(img, outscale=args.outscale)
    except Exception as e:
        print(f"Error during upscaling enhancement: {e}", file=sys.stderr)
        # Check for VRAM issues
        if "out of memory" in str(e).lower() and args.tile > 0:
            print("CUDA Out of Memory! Try lowering the --tile size (e.g., --tile 128).", file=sys.stderr)
        sys.exit(1)

    # Optionally resize to a target width
    if args.target_width > 0:
        output = resize_to_width(output, args.target_width)

    # Ensure parent output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Save output image
    cv2.imwrite(args.output, output)
    print(f"Successfully saved upscaled line art to '{args.output}'. Final shape: {output.shape}")


if __name__ == "__main__":
    main()
