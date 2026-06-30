#!/usr/bin/env python3
"""
segment_character.py
Combines SAM 2 automatic mask generation with ResNet-50 + Color Histogram matching
to automatically find and segment a specific character in a panel given their reference image.
"""

import argparse
import os
import sys
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

try:
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except ImportError:
    print(
        "Error: SAM 2 is not installed correctly or not in your python path. "
        "Please install it using: cd sam2 && pip install -e .",
        file=sys.stderr
    )
    sys.exit(1)


# Global variable to cache model loading
_dinov2_model = None

def get_dinov2_extractor(device):
    """Loads DINOv2-ViT-S/14 from torch.hub to use as feature extractor."""
    global _dinov2_model
    if _dinov2_model is not None:
        _dinov2_model = _dinov2_model.to(device)
        return _dinov2_model

    print("[Character Matcher] Loading DINOv2-ViT-S/14 feature extractor from PyTorch Hub...")
    try:
        _dinov2_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        _dinov2_model = _dinov2_model.to(device)
        _dinov2_model.eval()
    except Exception as e:
        print(f"Error loading DINOv2: {e}", file=sys.stderr)
        raise e
    return _dinov2_model


def extract_features(image_rgb, mask=None, device="cpu"):
    """
    Extracts visual features from an image region defined by a mask.
    Returns:
        - semantic_emb: 384-dim normalized embedding vector
        - color_hist: normalized Lab color histogram vector
    """
    h, w = image_rgb.shape[:2]
    
    # 1. Prepare masked crop
    if mask is not None:
        # Find bounding box of the mask
        ys, xs = np.where(mask > 0)
        if len(ys) == 0 or len(xs) == 0:
            return None, None
        ymin, ymax = ys.min(), ys.max()
        xmin, xmax = xs.min(), xs.max()
        
        # Calculate bounding box dimensions
        h_crop = ymax - ymin + 1
        
        # Adaptive focus: Only crop the top 50% (head & shoulders) if the character is close/large (height > 150px)
        # If it's a small distant figure, keep the full body so the model has enough pixels/context to match.
        if h_crop > 150:
            y_end = ymin + int(h_crop * 0.5)
            y_end = min(y_end, ymax)
        else:
            y_end = ymax
        
        crop_rgb = image_rgb[ymin:y_end+1, xmin:xmax+1]
        crop_mask = mask[ymin:y_end+1, xmin:xmax+1]
        
        # Mask out background (set to black)
        crop_masked = crop_rgb.copy()
        crop_masked[crop_mask == 0] = 0
    else:
        # If no mask (reference image), exclude white background pixels (RGB > 240)
        is_not_white = ~((image_rgb[:, :, 0] > 240) & (image_rgb[:, :, 1] > 240) & (image_rgb[:, :, 2] > 240))
        ys, xs = np.where(is_not_white)
        if len(ys) > 0 and len(xs) > 0:
            ymin, ymax = ys.min(), ys.max()
            xmin, xmax = xs.min(), xs.max()
            crop_rgb = image_rgb[ymin:ymax+1, xmin:xmax+1]
            crop_mask = is_not_white[ymin:ymax+1, xmin:xmax+1].astype(np.uint8) * 255
            
            crop_masked = crop_rgb.copy()
            crop_masked[crop_mask == 0] = 0
        else:
            crop_rgb = image_rgb
            crop_masked = image_rgb.copy()
            crop_mask = np.ones((h, w), dtype=np.uint8) * 255

    if crop_masked.size == 0:
        return None, None

    # 2. Extract Semantic Embedding using DINOv2 ViT-S/14
    extractor = get_dinov2_extractor(device)
    
    # Preprocessing matching DINOv2 input requirements
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),  # DINOv2 expects dimensions divisible by 14
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    pil_img = Image.fromarray(crop_masked)
    input_tensor = preprocess(pil_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        emb = extractor(input_tensor)
        emb = emb.float().flatten().cpu().numpy()
        
    # L2 normalize
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm

    # 3. Extract Lab Color Histogram
    # Convert cropped region to Lab color space
    crop_lab = cv2.cvtColor(crop_masked, cv2.COLOR_RGB2LAB)
    
    # Create an 8-bit mask of the foreground region
    mask_8u = (crop_mask > 0).astype(np.uint8) * 255
    
    # Calculate histograms for L, a, and b channels
    # Using 8 bins per channel to keep the descriptor simple and robust to lighting shifts
    bins = 8
    hist_l = cv2.calcHist([crop_lab], [0], mask_8u, [bins], [0, 256])
    hist_a = cv2.calcHist([crop_lab], [1], mask_8u, [bins], [0, 256])
    hist_b = cv2.calcHist([crop_lab], [2], mask_8u, [bins], [0, 256])
    
    # L1 normalize each histogram channel
    for h_channel in [hist_l, hist_a, hist_b]:
        h_norm = np.sum(h_channel)
        if h_norm > 0:
            h_channel /= h_norm
            
    color_hist = np.concatenate([hist_l.flatten(), hist_a.flatten(), hist_b.flatten()])
    
    return emb, color_hist


def match_and_segment(
    panel_path,
    ref_path,
    output_path,
    model_path="weights/sam2_hiera_large.pt",
    config_name="sam2_hiera_l.yaml",
    threshold=0.4,
    weight_semantic=0.6,
    min_area=1000,
    device="cpu"
):
    """Loads panel, generates segments, matches against reference, saves best segment."""
    print(f"[Character Matcher] Loading panel image: {panel_path}")
    panel_bgr = cv2.imread(panel_path)
    if panel_bgr is None:
        raise ValueError(f"Could not read panel image at {panel_path}")
    panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    
    # Check if the panel is grayscale (monochrome)
    is_grayscale = True
    if len(panel_bgr.shape) == 3 and panel_bgr.shape[2] == 3:
        diff_rg = np.abs(panel_bgr[:, :, 0].astype(np.int16) - panel_bgr[:, :, 1].astype(np.int16))
        diff_gb = np.abs(panel_bgr[:, :, 1].astype(np.int16) - panel_bgr[:, :, 2].astype(np.int16))
        if np.mean(diff_rg) > 3.0 or np.mean(diff_gb) > 3.0:
            is_grayscale = False
            
    if is_grayscale:
        print("[Character Matcher] Panel detected as grayscale (monochrome). Forcing semantic matching weight to 1.0.")
        weight_semantic = 1.0
    
    print(f"[Character Matcher] Loading reference image: {ref_path}")
    ref_bgr = cv2.imread(ref_path)
    if ref_bgr is None:
        raise ValueError(f"Could not read reference image at {ref_path}")
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    
    # Extract features for reference character
    print("[Character Matcher] Extracting reference features...")
    ref_emb, ref_color = extract_features(ref_rgb, mask=None, device=device)
    if ref_emb is None:
        raise ValueError("Failed to extract features from reference image.")
        
    # Load SAM 2 model
    print(f"[SAM 2] Loading model {config_name} with weights {model_path} on {device.upper()}...")
    if device == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
    sam_model = build_sam2(config_name, model_path, device=device)
    generator = SAM2AutomaticMaskGenerator(sam_model)
    
    print("[SAM 2] Running Automatic Mask Generation on panel...")
    with torch.inference_mode():
        masks = generator.generate(panel_rgb)
        
    print(f"[SAM 2] Generated {len(masks)} candidate mask regions.")
    
    scored_candidates = []
    
    for idx, mask_data in enumerate(masks):
        area = mask_data['area']
        if area < min_area:
            continue
            
        bool_mask = mask_data['segmentation']
        
        # Extract features for candidate mask
        cand_emb, cand_color = extract_features(panel_rgb, mask=bool_mask, device=device)
        if cand_emb is None:
            continue
            
        # 1. Cosine similarity for semantic features
        sem_sim = np.dot(ref_emb, cand_emb)
        
        # 2. Color correlation similarity (Lab space)
        # cv2.compareHist expects float32 arrays
        color_sim = cv2.compareHist(
            ref_color.astype(np.float32), 
            cand_color.astype(np.float32), 
            cv2.HISTCMP_CORREL
        )
        # Normalize color sim from [-1, 1] range to [0, 1]
        color_sim = max(0.0, (color_sim + 1.0) / 2.0)
        
        # Combined score
        combined_score = (weight_semantic * sem_sim) + ((1 - weight_semantic) * color_sim)
        
        scored_candidates.append({
            'idx': idx,
            'bbox': mask_data['bbox'],
            'area': area,
            'sem_sim': float(sem_sim),
            'color_sim': float(color_sim),
            'score': float(combined_score),
            'mask': bool_mask
        })
        
    # Sort candidates by combined score descending
    scored_candidates = sorted(scored_candidates, key=lambda x: x['score'], reverse=True)
    
    print("\n--- Match Results ---")
    for i, cand in enumerate(scored_candidates[:5]):
        x, y, w, h = cand['bbox']
        print(f"#{i+1}: Candidate Region {cand['idx']} | Bbox: [{x},{y},{w},{h}] | Area: {cand['area']} px")
        print(f"    Semantic Sim: {cand['sem_sim']:.4f} | Color Sim: {cand['color_sim']:.4f} | Combined Score: {cand['score']:.4f}")
        
    if not scored_candidates:
        print("[Character Matcher] No candidates found meeting minimum area constraint.")
        return False
        
    best_match = scored_candidates[0]
    if best_match['score'] < threshold:
        print(f"[Character Matcher] WARNING: Best match score ({best_match['score']:.4f}) is below threshold ({threshold}).")
        
    # Save the matching mask
    binary_mask = (best_match['mask'] * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, binary_mask)
    print(f"\n[Character Matcher] Success! Saved segment mask to '{output_path}' (score: {best_match['score']:.4f})")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Automatically match and segment a target character from a panel image."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input panel image")
    parser.add_argument("-r", "--reference", required=True, help="Path to character reference image/sheet")
    parser.add_argument("-o", "--output", required=True, help="Path to output binary PNG mask")
    parser.add_argument(
        "-m", "--model-path", default="weights/sam2_hiera_large.pt",
        help="Path to SAM 2 weights"
    )
    parser.add_argument(
        "-c", "--config", default="sam2_hiera_l.yaml",
        help="SAM 2 model config"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.4,
        help="Confidence threshold score to report a warning"
    )
    parser.add_argument(
        "--weight-semantic", type=float, default=0.6,
        help="Weight for semantic embedding matching vs color matching"
    )
    parser.add_argument(
        "--min-area", type=int, default=1000,
        help="Minimum area in pixels to consider a segment"
    )
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        success = match_and_segment(
            panel_path=args.input,
            ref_path=args.reference,
            output_path=args.output,
            model_path=args.model_path,
            config_name=args.config,
            threshold=args.threshold,
            weight_semantic=args.weight_semantic,
            min_area=args.min_area,
            device=device
        )
        if not success:
            sys.exit(1)
    except Exception as e:
        print(f"Error executing match-and-segment: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
