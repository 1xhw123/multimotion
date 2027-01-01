# MultiMotion: Multi-Subject Video Motion Transfer via Video Diffusion Transformer

[![arXiv](https://img.shields.io/badge/arXiv-2512.07500-b31b1b.svg)](https://arxiv.org/abs/2512.07500)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **MultiMotion: Multi-Subject Video Motion Transfer via Video Diffusion Transformer**, supporting **dual video diffusion backbones** out of the box:

- **Wan2.2-TI2V-5B** (`configs/wan22_i2v.yaml`, I2V & T2V): High-order **RectPC** flow solver (Eq. 11–12), occlusion-aware decoupled **Mask-AMF** with Key-side cross-frame mask constraint $\mathcal{M}_{cross}^{i,j}$ (Eq. 1, 3, 10), decoupled `attn1` early Key-only routing + mid-block Video-to-Video attention logit transfer (zero Value texture leakage), `attn2` Mask-Decoupled Multi-Object Attention (MDMA), and Mask-Trajectory Cross-Frame Attention Loss (MTA-Loss).
- **CogVideoX-5B-I2V** (`configs/cogvideox_i2v.yaml`, I2V): Foreground-masked early K/V attention injection (`v_bg = 0`, frame-0 anchored), zero-overhead Block-Flash MDMA, chained DIS optical-flow & SAM 2 mask-guided warped Gaussian noise, occlusion-aware decoupled **Mask-AMF** with Key-side cross-frame mask constraint $\mathcal{M}_{cross}^{i,j}$ (Eq. 1, 3, 10), and MTA-Loss.

---

## 1. Installation

```bash
# 0) Clone the repository
git clone https://github.com/1xhw123/multimotion.git
cd multimotion

# 1) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2) Install PyTorch (adjust CUDA version for your machine) and core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 3) Install SAM 2 and CoTracker3 (for mask extraction and Motion Fidelity evaluation)
pip install git+https://github.com/facebookresearch/sam2.git
pip install git+https://github.com/facebookresearch/co-tracker.git
```

### Model Checkpoints

Download the backbone checkpoint(s) you plan to run, plus SAM 2 and evaluation weights, into `checkpoints/` (or pass custom paths via YAML / `--model_path` / `--clip_path`):

```bash
mkdir -p checkpoints/sam2.1-hiera-large checkpoints/cotracker

# Backbone A: Wan2.2-TI2V-5B (Diffusers format, supports both I2V and T2V)
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --local-dir checkpoints/Wan2.2-TI2V-5B-Diffusers

# Backbone B: CogVideoX-5B-I2V (Diffusers format)
huggingface-cli download THUDM/CogVideoX-5b-I2V \
  --local-dir checkpoints/CogVideoX-5b-I2V

# SAM 2.1 Hiera Large (for extracting multi-object masks on custom videos)
wget -O checkpoints/sam2.1-hiera-large/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

# CLIP ViT-B/32 (for Text Similarity and Temporal Consistency evaluation)
huggingface-cli download openai/clip-vit-base-patch32 \
  --local-dir checkpoints/clip-vit-base-patch32

# CoTracker3 offline checkpoint (optional; auto-downloads via torch.hub if omitted)
wget -O checkpoints/cotracker/scaled_offline.pth \
  https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
```

Expected directory layout:

```text
checkpoints/
├── Wan2.2-TI2V-5B-Diffusers/
├── CogVideoX-5b-I2V/
├── sam2.1-hiera-large/sam2.1_hiera_large.pt
├── clip-vit-base-patch32/
└── cotracker/scaled_offline.pth
```

> **Native Wan2.2 Shards**: If you already have native `Wan-AI/Wan2.2-TI2V-5B` safetensors shards (`diffusion_pytorch_model-*-of-00003.safetensors`), pass `--wan22_raw_shards <shards_dir> --wan22_vae_path <diffusers_vae_dir> --wan22_text_encoder_path <umt5_dir>` (or set `raw_shards_dir`, `vae_path`, `text_encoder_path` in `configs/wan22_i2v.yaml`).

---

## 2. Quick Start

### Run Bundled Multi-Object Cases (`cases/`)

Four multi-object showcase cases (each with `ref.mp4`, SAM 2 `masks.npz`, and `target_first_frame.png`) are bundled under `cases/`:
- `case1_two_cats`: Two cats playing → a fox and a rabbit playing
- `case2_dog_and_cat`: A dog and a cat playing → a sheep and a badger playing in the grass
- `case3_two_dogs`: Two dogs looking around → two koalas looking around
- `case4_two_bears`: Two bears eating → a camel and a panda eating

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}

# 1) Wan2.2-TI2V-5B (I2V) — all 4 bundled cases + 3-metric evaluation
bash scripts/run_cases.sh all wan22_i2v

# 2) CogVideoX-5B-I2V — all 4 bundled cases + 3-metric evaluation
bash scripts/run_cases.sh all cogvideox_i2v

# 3) Run a single case on either backbone
python3 scripts/run_cases.py --backbone wan22_i2v --case case2_dog_and_cat --eval
python3 scripts/run_cases.py --backbone cogvideox_i2v --case case2_dog_and_cat --eval
```

Outputs are written to `outputs/cases_<backbone>/<case_id>/` (`<backbone>.mp4`, `<case_id>_grid.png`, and `cases_metrics.json`).

### Run on a Custom Video

**Wan2.2-TI2V-5B (I2V, default):**
```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
python3 scripts/run_multimotion.py \
  --backbone wan22_i2v \
  --config configs/wan22_i2v.yaml \
  --ref_video path/to/video.mp4 \
  --target_image path/to/target_first_frame.png \
  --masks_npz path/to/masks.npz \
  --source_prompt "A dog and a cat are playing." \
  --target_prompt "A sheep and a badger are playing in the grass." \
  --subject_phrases "sheep" "badger" \
  --output_dir outputs/custom_wan22
```

**CogVideoX-5B-I2V:**
```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
python3 scripts/run_multimotion.py \
  --backbone cogvideox_i2v \
  --config configs/cogvideox_i2v.yaml \
  --ref_video path/to/video.mp4 \
  --target_image path/to/target_first_frame.png \
  --masks_npz path/to/masks.npz \
  --source_prompt "A dog and a cat are playing." \
  --target_prompt "A sheep and a badger are playing in the grass." \
  --subject_phrases "sheep" "badger" \
  --output_dir outputs/custom_cogvideox
```

**Wan2.2-TI2V-5B Pure T2V (no target first frame required):**
```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
python3 scripts/run_multimotion.py \
  --backbone wan22_t2v \
  --config configs/wan22_i2v.yaml \
  --ref_video path/to/video.mp4 \
  --masks_npz path/to/masks.npz \
  --source_prompt "Two dogs are looking around." \
  --target_prompt "Two koalas are looking around." \
  --output_dir outputs/custom_wan22_t2v
```

---

## 3. Unit Tests

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
python3 tests/test_components.py
```

---

## 4. Acknowledgements

This codebase builds upon [Wan2.2](https://github.com/Wan-Video/Wan2.2), [CogVideoX](https://github.com/THUDM/CogVideo), [SAM 2](https://github.com/facebookresearch/sam2), [CoTracker3](https://github.com/facebookresearch/co-tracker), and [DiTFlow](https://github.com/ditflow/ditflow).
