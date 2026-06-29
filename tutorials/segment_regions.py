#!/usr/bin/env python3
"""
segment_regions.py
Uses Segment Anything Model 2 (SAM 2) to segment images.
Supports automatic all-region segmentation and interactive point-prompt segmentation.
Outputs binary PNG masks.
"""

import argparse
import os
import sys
import numpy as np
import cv2
import torch

try:
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print(
        "Error: SAM 2 is not installed correctly or not in your python path. "
        "Please install it using: pip install git+https://github.com/facebookresearch/sam2.git",
        file=sys.stderr
    )
    sys.exit(1)


def parse_points(point_strings):
    """Parses list of 'x,y' strings into a list of [x, y] coordinates."""
    points = []
    for p_str in point_strings:
        try:
            x_str, y_str = p_str.split(',')
            points.append([int(x_str), int(y_str)])
        except ValueError:
            print(f"Error: Point format must be 'x,y', got '{p_str}'.", file=sys.stderr)
            sys.exit(1)
    return points


def main():
    parser = argparse.ArgumentParser(
        description="Segment images into binary PNG masks using Segment Anything 2 (SAM 2)."
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Path to input image"
    )
    parser.add_argument(
        "-o", "--output-dir", default="outputs/masks", help="Directory to save generated masks"
    )
    parser.add_argument(
        "-m", "--model-path", default="weights/sam2_hiera_small.pt",
        help="Path to SAM 2 model weights (.pt or .pth)"
    )
    parser.add_argument(
        "-c", "--config", default="sam2_hiera_s.yaml",
        help="SAM 2 config name (e.g. sam2_hiera_s.yaml)"
    )
    parser.add_argument(
        "--mode", choices=["auto", "interactive"], default="auto",
        help="Segmentation mode: 'auto' (segment everything) or 'interactive' (segment using points)"
    )
    
    # Interactive mode arguments
    parser.add_argument(
        "--point", action="append", default=[],
        help="Interactive mode: Coordinate prompt 'x,y' (e.g. --point 500,600). Can specify multiple."
    )
    parser.add_argument(
        "--label", action="append", type=int, default=[],
        help="Interactive mode: Prompt label (1 for foreground, 0 for background). Matches --point count."
    )
    parser.add_argument(
        "--out-name", default="interactive_mask.png",
        help="Interactive mode: Output file name for the generated mask."
    )
    
    # Filtering / Tuning arguments
    parser.add_argument(
        "--min-area", type=int, default=100,
        help="Automatic mode: Minimum area in pixels to keep a segment (filters small noise)."
    )

    args = parser.parse_args()

    # Validate input image exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # Validate weights exist
    if not os.path.exists(args.model_path):
        print(f"Error: Model weights not found at '{args.model_path}'.", file=sys.stderr)
        sys.exit(1)

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SAM 2 on: {device.upper()}")
    if device == "cuda":
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")

    # Load input image
    image_bgr = cv2.imread(args.input)
    if image_bgr is None:
        print(f"Error: Could not read image at '{args.input}'", file=sys.stderr)
        sys.exit(1)
    
    # SAM 2 works on RGB images
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    print(f"Loaded image: {w}x{h}")

    # Load model
    print(f"Loading SAM 2 model '{args.config}' with weights '{args.model_path}'...")
    try:
        # Load model using bfloat16 or float16 on GPU to optimize VRAM
        if device == "cuda":
            torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
            # Enable TF32 for speed
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        sam2_model = build_sam2(args.config, args.model_path, device=device)
        print("SAM 2 model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "auto":
        print("Running Automatic Mask Generation...")
        # Initialize generator
        generator = SAM2AutomaticMaskGenerator(sam2_model)
        
        # Run generator
        with torch.inference_mode():
            masks = generator.generate(image_rgb)
        
        print(f"Generated {len(masks)} candidate masks.")
        
        # Filter and save masks
        saved_count = 0
        # Sort masks by area descending
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        for idx, mask_data in enumerate(masks):
            area = mask_data['area']
            if area < args.min_area:
                continue
            
            # Extract boolean mask and convert to 8-bit binary image
            bool_mask = mask_data['segmentation']
            binary_mask = (bool_mask * 255).astype(np.uint8)
            
            out_path = os.path.join(args.output_dir, f"region_{idx:03d}.png")
            cv2.imwrite(out_path, binary_mask)
            saved_count += 1
            
        print(f"Saved {saved_count} masks (filtered out {len(masks) - saved_count} small regions below {args.min_area} px) to '{args.output_dir}'")

    elif args.mode == "interactive":
        print("Running Interactive Mask Prediction...")
        
        # Validate interactive arguments
        if not args.point:
            print("Error: Interactive mode requires at least one point prompt (--point x,y).", file=sys.stderr)
            sys.exit(1)
        if len(args.point) != len(args.label):
            print(f"Error: Number of --point ({len(args.point)}) and --label ({len(args.label)}) arguments must match.", file=sys.stderr)
            sys.exit(1)
            
        # Parse prompt points and labels
        input_points = np.array(parse_points(args.point), dtype=np.float32)
        input_labels = np.array(args.label, dtype=np.int32)
        
        print(f"Prompts: Points = {input_points.tolist()}, Labels = {input_labels.tolist()}")
        
        # Setup predictor
        predictor = SAM2ImagePredictor(sam2_model)
        
        with torch.inference_mode():
            predictor.set_image(image_rgb)
            # predict returns multiple masks; multimask_output=True outputs 3 resolutions
            # We select the highest scoring one.
            masks, scores, logits = predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            
        # Find best mask index based on scores
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        best_mask = masks[best_idx]
        
        print(f"Selected mask {best_idx} with prediction score: {best_score:.4f}")
        
        # Save output mask
        binary_mask = (best_mask * 255).astype(np.uint8)
        out_path = os.path.join(args.output_dir, args.out_name)
        cv2.imwrite(out_path, binary_mask)
        print(f"Saved interactive mask to '{out_path}'")


if __name__ == "__main__":
    main()
