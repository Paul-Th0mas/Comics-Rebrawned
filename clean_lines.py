#!/usr/bin/env python3
"""
clean_lines.py
Refines and cleans raw sketches or black-and-white webtoon panels.
Removes scanner noise, paper texture, and pencil shadows using OpenCV.
"""

import argparse
import sys
import os
import cv2
import numpy as np


def adjust_gamma(image, gamma=1.0):
    """Applies gamma correction to adjust midtones."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def clean_grayscale(img, bilateral_d, sigma_color, sigma_space, gamma):
    """
    Cleans the line art while preserving grayscale anti-aliasing.
    Uses bilateral filtering to smooth out noise without blurring edges,
    and contrast stretching to push background to white and lines to black.
    """
    # 1. Convert to grayscale if color
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Apply bilateral filter to smooth textures (e.g. paper grain) while preserving edges
    if bilateral_d > 0:
        filtered = cv2.bilateralFilter(gray, bilateral_d, sigma_color, sigma_space)
    else:
        filtered = gray

    # 3. Apply Gamma correction if specified
    if gamma != 1.0:
        filtered = adjust_gamma(filtered, gamma)

    # 4. Contrast stretching: rescale intensities so that light gray becomes pure white
    # We find the min and max intensity values.
    # To be robust to minor black/white noise, we can use percentiles.
    min_val, max_val = np.percentile(filtered, (2, 98))
    
    # Avoid division by zero
    if max_val <= min_val:
        max_val = min_val + 1

    # Stretch contrast: output = (input - min_val) * (255 / (max_val - min_val))
    stretched = np.clip((filtered.astype(np.float32) - min_val) * (255.0 / (max_val - min_val)), 0, 255).astype(np.uint8)

    return stretched


def clean_binary(img, bilateral_d, sigma_color, sigma_space, block_size, c_val):
    """
    Binarizes the sketch using adaptive thresholding.
    Produces pure black-and-white pixels, ideal for sharp line art.
    """
    # 1. Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Smooth noise
    if bilateral_d > 0:
        filtered = cv2.bilateralFilter(gray, bilateral_d, sigma_color, sigma_space)
    else:
        filtered = gray

    # 3. Adaptive Thresholding
    # ADAPTIVE_THRESH_GAUSSIAN_C computes threshold for pixel as a weighted sum of neighborhood minus C.
    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_val
    )

    return binary


def main():
    parser = argparse.ArgumentParser(
        description="Clean and refine raw sketches or B&W manga/webtoon panels."
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Path to input raw image/panel"
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Path to save the cleaned line art"
    )
    parser.add_argument(
        "--mode",
        choices=["binary", "grayscale"],
        default="binary",
        help="Cleaning mode: 'binary' (adaptive thresholding) or 'grayscale' (contrast stretching)",
    )
    parser.add_argument(
        "--bilateral-d",
        type=int,
        default=5,
        help="Bilateral filter diameter (neighborhood). Set to 0 to disable smoothing.",
    )
    parser.add_argument(
        "--sigma-color",
        type=float,
        default=75.0,
        help="Bilateral filter color sigma. Larger values mix more distant colors.",
    )
    parser.add_argument(
        "--sigma-space",
        type=float,
        default=75.0,
        help="Bilateral filter coordinate space sigma. Larger values smooth wider areas.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=15,
        help="Block size for adaptive thresholding (must be an odd integer >= 3).",
    )
    parser.add_argument(
        "--c-val",
        type=float,
        default=10.0,
        help="Constant subtracted from the mean or weighted mean in adaptive thresholding.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Gamma correction value (grayscale mode only). Values < 1.0 darken lines, > 1.0 lighten midtones.",
    )

    args = parser.parse_args()

    # Verify input exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # Validate block_size
    if args.mode == "binary":
        if args.block_size < 3 or args.block_size % 2 == 0:
            print("Error: --block-size must be an odd integer >= 3.", file=sys.stderr)
            sys.exit(1)

    # Load image
    img = cv2.imread(args.input)
    if img is None:
        print(f"Error: Could not decode image from '{args.input}'.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading '{args.input}' (shape: {img.shape})...")

    # Run processing
    if args.mode == "binary":
        print(f"Cleaning in BINARY mode (adaptive threshold, block_size={args.block_size}, c={args.c_val})...")
        result = clean_binary(
            img,
            args.bilateral_d,
            args.sigma_color,
            args.sigma_space,
            args.block_size,
            args.c_val
        )
    else:
        print(f"Cleaning in GRAYSCALE mode (contrast stretching, gamma={args.gamma})...")
        result = clean_grayscale(
            img,
            args.bilateral_d,
            args.sigma_color,
            args.sigma_space,
            args.gamma
        )

    # Create output directory if it doesn't exist
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Save output
    cv2.imwrite(args.output, result)
    print(f"Successfully saved cleaned line art to '{args.output}'.")


if __name__ == "__main__":
    main()
