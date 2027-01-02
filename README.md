# ATELIER — PROJECT_AI_WARDROBE

AI Wardrobe, Body Proportion Lab & Interactive Fitting Room built with **FastAPI**, **MediaPipe**, **FashionCLIP**, and a **Modal `L4` Hybrid Vision Scanner** (`SegFormer` + `rembg` + `CIELAB` + `Qwen2.5-VL-7B` + `FashionCLIP`).

## Key Features
- **Hybrid Clothing Scanner (`modal_clothing_scanner.py`):**
  - 4-stage pipeline on Modal `L4` GPU: Garment segmentation (`SegFormer-B2-Clothes` + `rembg` transparent cutouts) → deterministic **CIELAB K-Means** color extraction → **Qwen2.5-VL-7B-Instruct** (4-bit NF4) structured attributes (`fabric`, `season`, `formality`, `secondary_styles`) → **FashionCLIP** 512-dim visual embeddings.
  - Supports both single-item flat-lays (`/clothing/analyze`) and full-outfit multi-garment scans (`/clothing/analyze-outfit`), with automatic local `FashionCLIP + CIELAB` fallback.
- **Body Lab (`modules/body_analyzer.py`):**
  - Auto-downloads MediaPipe `pose_landmarker.task` on first run.
  - Pose Quality Gate (tilt, alignment, A-pose check), band-averaged shoulder/waist/hip spans, gender-calibrated ratios (`unisex` / `male` / `female`), **2-View 3D elliptical circumference mode** (`/body/analyze-two-view`), and **skin undertone & personal color palette** extraction.
- **AI Stylist & Single-Use Recommender (`modules/recommender.py`, `modules/ai_stylist.py`):**
  - Multi-style matching, FashionCLIP visual coherence scoring, weather/season & skin undertone harmony.
  - **1-Click Auto Mix & Match** (`/outfit/auto-mix`) and **Single-Use Weekly Capsule Planner** (`/outfit/weekly-plan`) enforcing **1 garment = 1 wear before laundry**, plus **`POST /outfit/wear`** laundry sync.
  - **Lock, AI Complete & AI Upgrade** (`/outfit/complete`, `/outfit/optimize`) with Before → After swap diffs.
  - **Ask AI Stylist** (`/outfit/stylist-prompt`) supporting natural-language English & Indonesian prompts grounded strictly in your real closet.
- **Mobile-First Editorial Web UI (`static/index.html`):**
  - Clean desktop header + mobile bottom navigation bar (`Style`, `Closet`, `Body`, `Insights`).

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Hecccccy/PROJECT_AI_WARDROBE.git
   cd PROJECT_AI_WARDROBE
   ```
2. Create and activate a virtual environment (Python 3.11 or newer is required):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. *(Optional — Recommended for best clothing scan accuracy)* Deploy the Modal `L4` hybrid scanner using your own Modal account:
   ```bash
   modal setup
   modal deploy modal_clothing_scanner.py
   ```
   Set `CLOTHING_SCANNER_BACKEND=auto` (default), `modal`, or `local` if needed. Never commit `~/.modal.toml` or `.env` files.
6. Start the FastAPI server (MediaPipe `pose_landmarker.task` downloads automatically into `models/` on first body scan):
   ```bash
   uvicorn main:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.

## Run Tests
```bash
python -m pytest -v tests/test_upgraded_pipeline.py
```
