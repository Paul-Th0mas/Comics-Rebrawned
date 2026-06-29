# Technical Specification: AI-Assisted Webtoon Enhancement & Colorization

This document outlines the system architecture, machine learning models, and data pipeline for an automated, high-fidelity webtoon enhancement and colorization system. The goal of Phase 1 is to ingest raw line art, sketches, or low-resolution black-and-white panels, clean/upscale the line art, and generate flat or cell-shaded color layers with structural consistency across panels.

## 1. High-Level Pipeline Architecture

The enhancement and colorization pipeline is designed to be deterministic and customizable. Instead of running a completely unconstrained image-to-image generator, we utilize spatial constraints (Lineart ControlNets) and color hints to guarantee that the output respects the original creator's line-work and maintains character model consistency.

```
+------------------------------------------------------------------------------------+
|                             1. INPUT PREPROCESSING & CLEANING                      |
|                                                                                    |
|  [Raw Sketch/B&W Panel]                                                            |
|          |                                                                         |
|          v                                                                         |
|  [Line Art Refinement] ---> Custom thresholding / Contrast stretching              |
|          |                                                                         |
|          v                                                                         |
|  [Super-Resolution]   ---> Real-ESRGAN / AnimeJaNai (Upscale lines to high-res)    |
+------------------------------------------|-----------------------------------------+
                                           v
+------------------------------------------------------------------------------------+
|                             2. SEGMENTATION & FLAT COLORING                        |
|                                                                                    |
|  * SAM 2 / Semantic Segmentation: Automatically segments flat zones (skin, hair,   |
|    clothing, background) to create localized SVG/PNG color masks.                  |
|  * Color Swatch Registry: Stores character-specific HEX codes linked to identity.  |
+------------------------------------------|-----------------------------------------+
                                           v
+------------------------------------------------------------------------------------+
|                             3. AI COLORIZATION ENGINE (Local GPU)                  |
|                                                                                    |
|  * Base Model: Stable Diffusion 1.5 / SDXL (Pruned Anime/Webtoon Checkpoints)      |
|  * Lineart ControlNet: Hard-locks the generator to the cleaned line-art canvas.    |
|  * Reference IP-Adapter: Feeds a color reference image of the character to         |
|    maintain palette consistency across panels.                                     |
|  * ControlNet Scribble (Optional): Injects sparse, user-placed color dots (hints). |
+------------------------------------------|-----------------------------------------+
                                           v
+------------------------------------------------------------------------------------+
|                             4. POST-PROCESSING & COMPOSITING                       |
|                                                                                    |
|  * Line-Art Recovery: Multiplies the original high-res line art back over the      |
|    AI-generated color layer to prevent blurred boundaries.                         |
|  * SVG Vectorization: Converts flat color boundaries into editable vector path     |
|    layers for final touch-ups in standard editing software (Clip Studio/Photoshop).|
+------------------------------------------------------------------------------------+
```

## 2. Technology Stack & Machine Learning Models

### Processing & Machine Learning Models (Python-based)
- **Real-ESRGAN (Compact/AnimeJaNai)**: A specialized generative adversarial network for anime-style image super-resolution. It cleans up JPEG compression artifacts and sharpens hand-drawn lines without blurring.
- **Stable Diffusion (SD 1.5) + ControlNet (Lineart/Scribble)**:
  - **Model Weights**: Specialized, highly optimized open-source weights (such as Anything V5, AnimeScreencap, or customized webtoon-focused fine-tunes).
  - **ControlNet Lineart**: Constrains the latent diffusion process to strictly follow the boundaries of the extracted black-and-white lines.
- **IP-Adapter (Image Prompt Adapter)**: A lightweight adapter that allows passing a single reference image (e.g., character concept sheet) to guide the color palette of the output, avoiding the need for heavy textual prompt engineering.
- **SAM 2 (Segment Anything Model 2)**: Isolates clothes, hair, and background regions to create clean, modular flat-color masks.

### Backend Application Layer (Fastify + Prisma)
- **API Delivery Platform**: Fastify (TypeScript) serving as a lightweight REST API to process batch image directories, save character palette configurations, and serialize canvas paths.
- **Database Engine**: PostgreSQL containing character-specific visual configuration schemes, color palettes, and panel metadata.

## 3. Data Schema & Asset Management

To allow manual adjustments and keep the pipeline modular, the backend does not store flat flattened images. It stores references to the line art, the generated color fills, and character color keys.

```typescript
interface CharacterColorRegistry {
  id: string;                  // Character UUID
  name: string;
  palette: {
    hair: string;              // HEX color code
    skin: string;
    primaryOutfit: string;
    secondaryOutfit: string;
    eyes: string;
  };
  referenceImageId: string;    // AWS S3/Cloudflare R2 path to character visual reference sheet
}

interface WebtoonPanelEnhancementConfig {
  id: string;                  // Panel UUID
  chapterId: string;
  sequenceOrder: number;
  originalRawUrl: string;      // S3 path to raw input sketch
  cleanedLineArtUrl: string;   // S3 path to upscaled, binarized line art
  segmentedMasks: Array<{
    regionName: 'hair' | 'skin' | 'clothing_upper' | 'clothing_lower' | 'background';
    characterId?: string;      // Maps to CharacterColorRegistry if applicable
    svgPathUrl: string;        // Path to vector mask
    colorValue: string;        // Target color applied
  }>;
  finalColorizedUrl: string;   // S3 path to finished composite image
}
```

## 4. Architectural Deep-Dive: The Colorization & Enhancement Pipeline

### Step 1: Line Cleaning and Super-Resolution
Sketches and manga scans often suffer from scanning noise, paper grain, and compression artifacts.
- **Adaptive Thresholding**: The raw input is binarized using local adaptive thresholding to convert gray pencil lines to deep black pixels.
- **Super-Resolution Upscaling**: The lines are processed through Real-ESRGAN-Anime to upscale the panel to $2048\text{px}$ width. The model reconstructs smooth vector-like lines from raster inputs.

### Step 2: Semantic Palette Projection
To ensure that character clothes and hair are colored consistently across 50+ panels without manual painting:
- **Character Identification**: The system queries the character database for the registered color swatch matching the detected actor in the panel.
- **IP-Adapter Prompting**: The character's reference sheet is converted into a visual embedding and passed as an image prompt via IP-Adapter.
- **ControlNet Lineart Constraint**: The upscaled line art is fed into the ControlNet preprocessor.
- The generative model's denoising process is conditioned on the line boundaries ($C_{\text{line}}$) and the character style embeddings ($C_{\text{style}}$). The final latent output represents the synthesized flat colors restricted entirely to the hand-drawn contours.

### Step 3: Resolving Spatial Consistency & Color Bleed
AI colorization can suffer from color bleed (e.g., skin color leaking into hair). We solve this using a hybrid raster-vector model:
- **SAM 2 Masking**: SAM 2 segments the cleaned line art into closed-loop vector shapes.
- **Mask-Guided Denoising / Inpainting**: When processing complex areas, the diffusion model runs localized inpainting inside specific segment masks rather than generating the entire canvas in one pass. This guarantees absolute zero color bleed across line boundaries.

### Original Line Overlay (The Composite)
Once the AI generates the colored canvas, we apply a mathematical Multiply operation of the original, high-resolution line-art layer over the color canvas:
$$\text{Pixel}_{\text{final}} = \text{Pixel}_{\text{line-art}} \times \text{Pixel}_{\text{AI-color}}$$
This ensures that all original pen strokes, cross-hatching, and line weights are preserved perfectly sharp and unblurred.

## 5. Local Hardware Optimization (RTX 3060 / 6GB VRAM)

Unlike Phase 2's frame-by-frame animation pipeline, this coloring and enhancement pipeline is extremely efficient and perfectly suited for local hardware:
- **Stable Diffusion 1.5 (FP16 with xFormers)**: Running SD 1.5 at $512\text{px}$ or $768\text{px}$ resolution with a single ControlNet model requires only $3.5\text{ GB}$ to $4.2\text{ GB}$ of VRAM.
- **Tiled VAE Decoding**: To upscale panels to $2048\text{px}$ for final output without hitting out-of-memory (OOM) errors, the pipeline uses Tiled VAE decoding. This processes the high-resolution output in small spatial tiles (e.g., $256 \times 256$ chunks) across the GPU, keeping VRAM utilization below the $6\text{ GB}$ threshold.
- **Inference Speed**: On an RTX 3060, a single panel can be cleaned, segmented, and colorized in 8 to 15 seconds, allowing a full 50-panel chapter to be completed in under 12 minutes.
