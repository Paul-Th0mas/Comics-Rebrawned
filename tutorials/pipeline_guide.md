# Webtoon Line Art Cleaning & Upscaling - Step-by-Step Guide

This guide walks you through setting up the environment, installing dependencies, downloading model weights, and running the line-cleaning and super-resolution pipeline.

---

## 1. WSL Environment Verification

Before starting, ensure that WSL has access to your NVIDIA GPU (RTX 3060) and that CUDA drivers are correctly set up on your host system.

Open your WSL2 terminal (Ubuntu 24.04) and run:
```bash
nvidia-smi
```
You should see your RTX 3060 listed with its VRAM size and the active driver details.

---

## 2. Setting Up Python Virtual Environment (`venv`)

We will configure a Python virtual environment to keep your global system packages clean. Run these commands inside your project root directory (`/home/paul/projects/Comics-Reborn`):

1. **Install Python virtual environment packages (if not already installed)**:
   ```bash
   sudo apt update
   sudo apt install -y python3-venv python3-pip python3-dev
   ```

2. **Create the virtual environment**:
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment**:
   ```bash
   source venv/bin/activate
   ```
   *(You should see `(venv)` prepended to your command prompt)*

4. **Upgrade baseline package managers**:
   ```bash
   pip install --upgrade pip setuptools wheel
   ```

---

## 3. Installing CUDA-Enabled PyTorch & Dependencies

To ensure that PyTorch utilizes your RTX 3060 GPU and runs with CUDA acceleration:

1. **Install PyTorch with CUDA 12.1 support**:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

2. **Verify PyTorch CUDA Visibility**:
   Execute this Python one-liner to verify that PyTorch detects your GPU:
   ```bash
   python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
   ```
   It should output:
   ```
   CUDA Available: True
   Device Name: NVIDIA GeForce RTX 3060
   ```

3. **Install Packages from `requirements.txt`**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 4. Troubleshooting Known Package Issues

### Bug 1: `basicsr` and Python 3.10+ (`collections` Attribute Error)
Modern Python versions removed `collections.MutableMapping`, which `basicsr` depends on (it now lives in `collections.abc.MutableMapping`). This causes the error:
`AttributeError: module 'collections' has no attribute 'MutableMapping'`.

**The Fix**:
Run this command inside your activated virtual environment to patch the `basicsr` source code automatically:
```bash
python -c "
import os, basicsr
path = os.path.dirname(basicsr.__file__)
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith('.py'):
            fpath = os.path.join(root, file)
            with open(fpath, 'r') as f:
                content = f.read()
            if 'collections.MutableMapping' in content:
                print('Patching collections.MutableMapping in', fpath)
                with open(fpath, 'w') as f:
                    f.write(content.replace('collections.MutableMapping', 'collections.abc.MutableMapping'))
"
```

### Bug 2: `basicsr` Tensorboard circular import or depreciation warnings
If you see circular import warnings or TB logging errors, you can safely ignore them as we are using the RRDBNet model architecture directly for upscaling inference and not training models.

---

## 5. Downloading Real-ESRGAN Weights

We use `RealESRGAN_x4plus_anime_6B.pth`, a highly optimized model for cartoon, illustration, and line-art upscaling.

1. **Create a weights folder**:
   ```bash
   mkdir -p weights
   ```

2. **Download the weights checkpoint file**:
   ```bash
   wget -O weights/RealESRGAN_x4plus_anime_6B.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
   ```
   *(If `wget` is not installed, you can use `curl -L -o weights/RealESRGAN_x4plus_anime_6B.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth`)*

---

## 6. Running the Pipeline

Create test folders for input and output:
```bash
mkdir -p inputs outputs
```
Place your raw sketch or B&W panel image in `inputs/panel_raw.png` (or `.jpg`).

### Step A: Clean/Binarize raw line art
Use `clean_lines.py` to extract pure black lines and remove paper shading/noise.

**Option 1: Pure Binary Output (Adaptive Gaussian thresholding - Recommended for clean ink)**
```bash
python clean_lines.py -i inputs/panel_raw.png -o inputs/panel_cleaned.png --mode binary --block-size 15 --c-val 10
```

**Option 2: Grayscale Cleaning (Preserves anti-aliasing & cross-hatching - Recommended for pencil sketches)**
```bash
python clean_lines.py -i inputs/panel_raw.png -o inputs/panel_cleaned.png --mode grayscale --gamma 1.0
```

*Tip: If lines disappear, decrease `--c-val` (e.g. to 5) or increase `--block-size`. If shadows/grain remain, increase `--c-val` (e.g. to 15).*

### Step B: Upscale to High-Resolution
Use `upscale_lines.py` to upscale the cleaned drawing to exactly 2048px width.

```bash
python upscale_lines.py -i inputs/panel_cleaned.png -o outputs/panel_final_lines.png -m weights/RealESRGAN_x4plus_anime_6B.pth --tile 256 --target-width 2048
```

---

## 7. Verification Checklist

To confirm everything works correctly, verify the following:
1. [ ] Check that `outputs/panel_final_lines.png` exists and is readable.
2. [ ] Check the image width is exactly `2048` pixels:
   ```bash
   python -c "import cv2; img=cv2.imread('outputs/panel_final_lines.png'); print('Output Dimensions:', img.shape)"
   ```
3. [ ] Visually verify that pen strokes are solid black, noise/paper grain has been completely removed, and edges are sharp (not blurry or jagged).
