# Comics-Reborn: AI-Assisted Webtoon Enhancement & Colorization

An automated and interactive pipeline for high-fidelity webtoon panel refinement. This tool helps ingest raw sketch panels or low-resolution black-and-white drawings, clean and upscale them to professional print/web standards, and segment visual regions (like clothing, skin, hair, and backgrounds) to prepare them for AI-driven colorization.

---

## 📂 Project Directory Structure

Following standard FastAPI conventions and keeping the workspace clean:

```
Comics-Reborn/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI App: Loads SAM 2 once and hosts REST endpoints
│   └── static/
│       └── index.html       # Segmentation Studio: Interactive click-to-segment Web UI
│
├── tutorials/               # Documentation & CLI reference scripts
│   ├── architecture.md      # System architecture specification
│   ├── pipeline_guide.md    # Guide for WSL, python environment, and upscaling setup
│   ├── segmentation_guide.md# Guide for manual SAM 2 segmentation
│   └── segment_regions.py   # CLI script wrapper for standalone SAM 2 running
│
├── clean_lines.py           # CLI: Binarization and adaptive cleaning of raw panel inputs
├── upscale_lines.py         # CLI: Super-resolution using Real-ESRGAN-Anime
├── requirements.txt         # Package dependencies (PyTorch, OpenCV, Real-ESRGAN)
│
├── weights/                 # Model weight checkpoints (ignored by Git)
├── inputs/                  # Raw and intermediate test panel files (ignored by Git)
└── outputs/                 # Upscaled outputs and generated masks (ignored by Git)
```

---

## ⚡ Quick Start: Setting Up & Running

Detailed step-by-step setup guides can be found in [pipeline_guide.md](file:///Ubuntu-24.04/home/paul/projects/Comics-Reborn/tutorials/pipeline_guide.md) and [segmentation_guide.md](file:///Ubuntu-24.04/home/paul/projects/Comics-Reborn/tutorials/segmentation_guide.md). Below is the quick-start reference.

### 1. Set Up Environment & Dependencies
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade packaging tools and install CUDA PyTorch
pip install --upgrade pip setuptools wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart
```

### 2. Install Segment Anything 2 (SAM 2)
```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
# Install in editable mode (skipping CUDA compile if you don't have compilation tools set up)
SAM2_BUILD_CUDA=0 pip install -e .
cd ..
```

---

## 🎨 How to Run the Pipeline

### Step A: Clean and Binarize
Extract clean black lines from raw, shaded comic scans or pencil sketches:
```bash
python clean_lines.py -i inputs/panel_raw.png -o inputs/panel_cleaned.png --mode binary --block-size 15 --c-val 10
```

### Step B: Upscale to High-Res (2048px)
Upscale the cleaned drawing to a sharp 2048px width using the Real-ESRGAN anime model:
```bash
python upscale_lines.py -i inputs/panel_cleaned.png -o outputs/panel_final_lines.png -m weights/RealESRGAN_x4plus_anime_6B.pth --tile 256 --target-width 2048
```

### Step C: Segment Regions with the Web UI
Run the Interactive Segmentation Studio web app:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser to start clicking and isolating character panels visually!

---

## 🎮 Segmentation Studio Web UI Keyboard Shortcuts

Inside the Web UI canvas:
* `F` — Switch to **Foreground** prompt (green dot)
* `B` or **Right-Click** — Switch to **Background** prompt (red dot)
* `Enter` — **Generate** mask from prompt points
* `Ctrl + Z` — **Undo** the last placed point
* `Escape` — **Clear** all active points
* Click **Save Mask** to download the transparent binary PNG mask
