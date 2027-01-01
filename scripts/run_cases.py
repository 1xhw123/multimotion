"""
One-command showcase runner for MultiMotion on all 4 bundled multi-object cases (`cases/`).

Supports both training-free video diffusion backbones out of the box:
  - wan22_i2v     : Wan2.2-TI2V-5B (I2V) — RectPC solver + occlusion-aware Mask-AMF + K/V2V-Logit transfer + MDMA + MTA-Loss
  - wan22_t2v     : Wan2.2-TI2V-5B (T2V) — pure text-to-video mode (no target first frame required)
  - cogvideox_i2v : CogVideoX-5B-I2V     — foreground-masked K/V + Block-Flash MDMA + DIS warped noise + Mask-AMF + MTA-Loss

Usage:
  # Run all 4 bundled cases on Wan2.2-TI2V-5B (I2V) + 3-metric evaluation
  python3 scripts/run_cases.py --backbone wan22_i2v --case all --eval

  # Run all 4 bundled cases on CogVideoX-5B-I2V + 3-metric evaluation
  python3 scripts/run_cases.py --backbone cogvideox_i2v --case all --eval

  # Run a single case
  python3 scripts/run_cases.py --backbone wan22_i2v --case case2_dog_and_cat --eval
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from multimotion.cogvideox_pipeline import CogVideoXConfig, CogVideoXMultiMotionPipeline
from multimotion.mask_decomposition import load_masks_npz
from multimotion.video_utils import (
    load_video_frames,
    overlay_masks_on_video,
    save_filmstrip_grid,
    save_video_mp4,
)
from multimotion.wan22_pipeline import Wan22Config, Wan22MultiMotionPipeline


REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIGS = {
    "wan22_i2v": REPO_ROOT / "configs" / "wan22_i2v.yaml",
    "wan22_t2v": REPO_ROOT / "configs" / "wan22_i2v.yaml",
    "cogvideox_i2v": REPO_ROOT / "configs" / "cogvideox_i2v.yaml",
}


def _resolve_path(p: str | None) -> str | None:
    if p is None:
        return None
    if Path(p).exists():
        return p
    rel = REPO_ROOT / p
    return str(rel) if rel.exists() else p


def main():
    parser = argparse.ArgumentParser(description="Run bundled MultiMotion multi-object showcase cases")
    parser.add_argument(
        "--backbone",
        type=str,
        default="wan22_i2v",
        choices=["wan22_i2v", "wan22_t2v", "cogvideox_i2v"],
        help="Training-free video diffusion backbone",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override")
    parser.add_argument(
        "--case",
        type=str,
        default="all",
        help="Case ID (e.g. case1_two_cats, case2_dog_and_cat), comma-separated list, or 'all'",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None, help="Backbone Diffusers checkpoint path or HF repo ID")
    parser.add_argument("--wan22_raw_shards", type=str, default=None, help="Optional native Wan2.2 safetensors dir")
    parser.add_argument("--wan22_vae_path", type=str, default=None, help="Optional Wan2.2 Diffusers VAE dir")
    parser.add_argument("--wan22_text_encoder_path", type=str, default=None, help="Optional UMT5 text_encoder/tokenizer dir")
    parser.add_argument("--clip_path", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval", action="store_true", help="Compute Text Sim., Motion Fid., Temp. Cons.")
    args = parser.parse_args()

    backbone = args.backbone
    cfg_path = args.config or str(DEFAULT_CONFIGS[backbone])
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "outputs" / f"cases_{backbone}")
    out_root.mkdir(parents=True, exist_ok=True)

    cases_json = REPO_ROOT / "cases" / "cases.json"
    all_cases = json.loads(cases_json.read_text())
    if args.case.strip().lower() == "all":
        selected = all_cases
    else:
        wanted = {c.strip() for c in args.case.split(",")}
        selected = [c for c in all_cases if c["case_id"] in wanted]
        if not selected:
            avail = [c["case_id"] for c in all_cases]
            raise ValueError(f"No matching case for '{args.case}'. Available: {avail}")

    if backbone in ("wan22_i2v", "wan22_t2v"):
        cfg, raw = Wan22Config.from_yaml(cfg_path)
        cfg.mode = "i2v" if backbone == "wan22_i2v" else "t2v"
        if args.model_path is not None:
            cfg.model_path = args.model_path
        cfg.model_path = _resolve_path(cfg.model_path)
        if args.wan22_raw_shards is not None:
            cfg.raw_shards_dir = _resolve_path(args.wan22_raw_shards)
        if args.wan22_vae_path is not None:
            cfg.vae_path = _resolve_path(args.wan22_vae_path)
        if args.wan22_text_encoder_path is not None:
            cfg.text_encoder_path = _resolve_path(args.wan22_text_encoder_path)
        if args.steps is not None:
            cfg.num_inference_steps = args.steps
        fps = cfg.fps
        pipe = Wan22MultiMotionPipeline(cfg)
    else:
        cfg, raw = CogVideoXConfig.from_yaml(cfg_path)
        if args.model_path is not None:
            cfg.model_path = args.model_path
        cfg.model_path = _resolve_path(cfg.model_path)
        if args.steps is not None:
            cfg.num_inference_steps = args.steps
        fps = cfg.fps
        pipe = CogVideoXMultiMotionPipeline(cfg)

    evaluator = None
    if args.eval:
        from scripts.evaluate import VideoEvaluator

        clip_path = _resolve_path(
            args.clip_path or raw.get("model", {}).get("clip_model_path", "checkpoints/clip-vit-base-patch32")
        )
        evaluator = VideoEvaluator(clip_model_path=clip_path, use_cotracker=True)

    results = {}
    for item in selected:
        cid = item["case_id"]
        c_out = out_root / cid
        c_out.mkdir(parents=True, exist_ok=True)

        ref = load_video_frames(str(REPO_ROOT / item["ref_video"]), cfg.num_frames, cfg.width, cfg.height)
        masks = load_masks_npz(str(REPO_ROOT / item["masks_npz"]))
        rows = [("Input", ref), ("SAM 2 Masks", overlay_masks_on_video(ref, masks))]
        results[cid] = {}

        print(f"\n=== [{backbone}] [{cid}] {item['source_prompt']}  -->  {item['target_prompt']} ===", flush=True)

        tgt_img = None
        if backbone in ("wan22_i2v", "cogvideox_i2v"):
            tgt_rel = item.get("target_first_frame")
            if not tgt_rel:
                raise ValueError(f"Case '{cid}' is missing 'target_first_frame' required for {backbone}.")
            tgt_img = Image.open(REPO_ROOT / tgt_rel).convert("RGB")

        t0 = time.time()
        frames, info = pipe.transfer_motion(
            ref_frames_rgb=ref,
            source_prompt=item["source_prompt"],
            target_prompt=item["target_prompt"],
            pixel_masks=masks,
            target_image=tgt_img,
            subject_phrases=item.get("subject_phrases"),
            override_cfg={"seed": int(item.get("seed", cfg.seed))},
        )
        mp4_path = c_out / f"{backbone}.mp4"
        save_video_mp4(frames, str(mp4_path), fps=fps)
        (c_out / f"{backbone}_info.json").write_text(json.dumps(info, indent=2))
        rows.append((f"MultiMotion ({backbone})", frames))
        msg = f"  [{backbone}] saved -> {mp4_path} ({time.time() - t0:.1f}s)"
        if evaluator is not None:
            m = evaluator.evaluate_pair(ref, frames, item["target_prompt"], masks=masks)
            results[cid][backbone] = {k: m[k] for k in ("text_sim", "motion_fid", "temp_cons")}
            msg += f" | TS={m['text_sim']:.4f} | MF={m['motion_fid']:.4f} | TC={m['temp_cons']:.4f}"
        print(msg, flush=True)

        grid_path = c_out / f"{cid}_grid.png"
        save_filmstrip_grid(rows, str(grid_path))
        print(f"  Grid saved -> {grid_path}", flush=True)

    if evaluator is not None:
        (out_root / "cases_metrics.json").write_text(json.dumps(results, indent=2))
        print(f"\nMetrics saved -> {out_root / 'cases_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
