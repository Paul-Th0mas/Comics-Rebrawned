# Webtoon Region Segmentation Guide: Working with SAM 2

This guide walks you through setting up and using Segment Anything Model 2 (SAM 2) with the custom script [segment_regions.py](file:///Ubuntu-24.04/home/paul/projects/Comics-Reborn/tutorials/segment_regions.py) to segment and isolate elements of your line art panels (such as hair, clothing, skin, and backgrounds) for coloring.

Isolating these regions prevents color bleed and allows for clean, character-consistent localized color filling.

---

## 1. Environment Verification & SAM 2 Installation

Since SAM 2 compiles custom CUDA extensions for optimal speed, it is highly recommended to perform these steps inside your WSL2 environment (`Ubuntu-24.04`).

### Step 1: Activate Virtual Environment
Open your WSL2 terminal, navigate to the project directory, and activate the virtual environment:
```bash
cd /home/paul/projects/Comics-Reborn
source venv/bin/activate
```

### Step 2: Install SAM 2
To install SAM 2 directly in your virtual environment:

1. **Clone the official SAM 2 repository**:
   ```bash
   git clone https://github.com/facebookresearch/sam2.git
   cd sam2
   ```

2. **Install the package in editable mode**:
   - **Recommended (with CUDA compilation)**:
     If your CUDA toolkit is correctly set up in WSL:
     ```bash
     pip install -e .
     ```
   - **Troubleshooting Compilation Issues (Skip CUDA build)**:
     If the CUDA extension build fails (e.g. because of missing `CUDA_HOME` or mismatching compiler versions), you can skip compiling the custom CUDA kernels. SAM 2 will run in fallback PyTorch mode, which is still highly performant on your RTX 3060:
     ```bash
     SAM2_BUILD_CUDA=0 pip install -e .
     ```

3. **Return to the project root**:
   ```bash
   cd /home/paul/projects/Comics-Reborn
   ```

### Step 3: Verify the Installation
Run the following python one-liner to verify that SAM 2 is correctly installed and can detect your GPU:
```bash
python -c "import sam2; import torch; print('SAM 2 imported successfully!'); print('CUDA available:', torch.cuda.is_available())"
```

---

## 2. Downloading SAM 2 Weights

We use the lightweight and fast `sam2_hiera_small.pt` model weights, which are highly efficient and keep VRAM usage under 2 GB.

If the weights file is not already in your `weights/` directory, download it by running:

1. **Create the weights directory**:
   ```bash
   mkdir -p weights
   ```

2. **Download the model weights checkpoint**:
   ```bash
   wget -O weights/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
   ```
   *(If `wget` is not installed, you can use `curl -L -o weights/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt`)*

---

## 3. Running `segment_regions.py`

The script [segment_regions.py](file:///Ubuntu-24.04/home/paul/projects/Comics-Reborn/tutorials/segment_regions.py) supports two operation modes:
1. **Automatic (`auto`)**: Segments the entire image automatically and saves all detected regions as separate masks.
2. **Interactive (`interactive`)**: Segments a specific element using coordinate prompt points (foreground and background anchors).

### Mode A: Automatic Segmentation (`auto`)
In this mode, SAM 2 scans the image and extracts all closed-loop regions, sorting them from largest to smallest.

```bash
python tutorials/segment_regions.py \
  -i outputs/panel_final_lines.png \
  -o outputs/masks_auto \
  --mode auto \
  --min-area 150
```

#### Key Parameters:
* `-i`, `--input`: Path to input image (e.g. your cleaned and upscaled line art).
* `-o`, `--output-dir`: Directory where masks are saved.
* `--min-area 150`: Filters out small noise regions containing fewer than 150 pixels.

#### Output Structure:
The command creates `outputs/masks_auto/` containing binary PNG masks named `region_000.png`, `region_001.png`, etc., where:
* **White pixels (255)** represent the segmented region.
* **Black pixels (0)** represent the background.

---

### Mode B: Interactive Segmentation (`interactive`)
Interactive mode uses point prompts to isolate a single region (e.g. only the hair, or only a specific clothing item).

```bash
python tutorials/segment_regions.py \
  -i outputs/panel_final_lines.png \
  -o outputs/masks_interactive \
  --mode interactive \
  --point 1024,1024 --label 1 \
  --out-name center_mask.png
```

#### Prompts & Coordinate System:
* **`--point X,Y`**: Represents the pixel coordinates (horizontal X, vertical Y) on the input image.
* **`--label L`**: Specifies the type of prompt:
  * `1` (Foreground): Force this pixel's region to be included.
  * `0` (Background): Force this pixel's region to be excluded.

#### Advanced Example (Multiple Prompts):
If a mask is leaking into neighboring areas, you can add extra points to refine it. 
* Add a **foreground** prompt (`--label 1`) on the desired area.
* Add a **background** prompt (`--label 0`) on the leaking area to subtract it.

```bash
python tutorials/segment_regions.py \
  -i outputs/panel_final_lines.png \
  -o outputs/masks_interactive \
  --mode interactive \
  --point 1024,1024 --label 1 \
  --point 980,1050 --label 0 \
  --out-name refined_shirt_mask.png
```

> [!TIP]
> **Finding Pixel Coordinates**:
> You can easily find the `X,Y` pixel coordinates of an image by opening it in MS Paint, Photoshop, GIMP, or any browser inspector, and placing your cursor over the target location to read the status bar coordinates.

---

## 4. Verification and Diagnostic Checklist

To verify that your generated masks are correct:

1. **Verify files exist**:
   Ensure the output directory contains the generated `.png` mask files.
   ```bash
   ls -la outputs/masks_auto
   ```

2. **Verify binary mask format**:
   Run this quick Python script to check that the output mask is binary (only contains `0` and `255` values) and matches the input dimensions:
   ```bash
   python -c "
   import cv2, numpy as np
   img = cv2.imread('outputs/masks_interactive/center_mask.png', cv2.IMREAD_GRAYSCALE)
   unique_vals = np.unique(img)
   print('Dimensions:', img.shape)
   print('Unique pixel values:', unique_vals)
   assert all(val in [0, 255] for val in unique_vals), 'Mask is not binary!'
   "
   ```

---

## 5. Troubleshooting Common Errors

### Bug 1: `ImportError: No module named 'sam2'`
This occurs when python cannot locate the SAM 2 installation.
* **The Fix**: Ensure your virtual environment is active (`source venv/bin/activate`). If it is active, make sure you ran `pip install -e .` inside the cloned `sam2/` repository folder.

### Bug 2: `CUDA_HOME environment variable is not set`
This warning or error occurs during compilation when PyTorch can't find the CUDA development toolkit paths.
* **The Fix**: Install the CUDA toolkit inside WSL (`sudo apt install nvidia-cuda-toolkit`) or build without custom CUDA kernels by setting `export SAM2_BUILD_CUDA=0` before running `pip install -e .`.

### Bug 3: Out of Memory (OOM) on GPU
Although the model runs comfortably on the RTX 3060 (6GB VRAM), high-resolution images can sometimes exceed memory bounds.
* **The Fix**: Ensure you are using the lightweight small model config (`sam2_hiera_s.yaml`) and weights (`sam2_hiera_small.pt`). If VRAM remains an issue, you can temporarily force CPU execution by running PyTorch in CPU mode or adjusting your system's PyTorch VRAM allocation.
