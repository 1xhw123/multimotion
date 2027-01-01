"""
Main CLI to run training-free MultiMotion on any custom reference video + target prompt.

Supports:
  - Wan2.2-TI2V-5B (`--backbone wan22_i2v` or `wan22_t2v`, default config: `configs/wan22_i2v.yaml`)
  - CogVideoX-5B-I2V (`--backbone cogvideox_i2v`, default config: `configs/cogvideox_i2v.yaml`)
  - Automatic or prompted SAM 2 multi-object mask extraction (or precomputed `.npz`/`.npy` masks).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from multimotion.cogvideox_pipeline import CogVideoXConfig, CogVideoXMultiMotionPipeline
from multimotion.mask_decomposition import SAM2MaskExtractor, load_masks_npz, save_masks_npz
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


def main():
    parser = argparse.ArgumentParser(description="MultiMotion: Training-Free Multi-Subject Video Motion Transfer")
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=["wan22_i2v", "wan22_t2v", "cogvideox_i2v"],
        help="Backbone engine (inferred from --config if omitted; defaults to wan22_i2v)",
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--ref_video", type=str, required=True, help="Path to reference video (.mp4 or frame dir)")
    parser.add_argument("--source_prompt", type=str, required=True, help="Source video description")
    parser.add_argument("--target_prompt", type=str, required=True, help="Target prompt for motion transfer")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--target_image", type=str, default=None, help="Target first-frame image (required for I2V)")
    parser.add_argument(
        "--subject_phrases",
        type=str,
        nargs="+",
        default=None,
        help="Left-to-right per-object phrases in target_prompt for MDMA (e.g. --subject_phrases 'sheep' 'badger')",
    )
    parser.add_argument("--masks_npz", type=str, default=None, help="Precomputed SAM 2 masks (.npz/.npy)")
    parser.add_argument("--prompts_json", type=str, default=None, help="JSON file of SAM 2 object box/point prompts")
    parser.add_argument("--max_objects", type=int, default=2, help="Number of objects for auto SAM 2 discovery")
    parser.add_argument("--model_path", type=str, default=None, help="Backbone Diffusers checkpoint path or HF repo ID")
    parser.add_argument("--wan22_raw_shards", type=str, default=None, help="Optional native Wan2.2 safetensors dir")
    parser.add_argument("--wan22_vae_path", type=str, default=None, help="Optional Wan2.2 Diffusers VAE dir")
    parser.add_argument("--wan22_text_encoder_path", type=str, default=None, help="Optional UMT5 text_encoder/tokenizer dir")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--opt_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # Infer backbone cleanly when only --config is passed
    backbone = args.backbone
    if backbone is None:
        if args.config is not None and "cogvideo" in Path(args.config).name.lower():
            backbone = "cogvideox_i2v"
        else:
            backbone = "wan22_i2v"

    cfg_path = args.config or str(DEFAULT_CONFIGS[backbone])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if backbone in ("wan22_i2v", "wan22_t2v"):
        cfg, raw = Wan22Config.from_yaml(cfg_path)
        cfg.mode = "i2v" if backbone == "wan22_i2v" else "t2v"
        if args.model_path is not None:
            cfg.model_path = args.model_path
        if args.wan22_raw_shards is not None:
            cfg.raw_shards_dir = args.wan22_raw_shards
        if args.wan22_vae_path is not None:
            cfg.vae_path = args.wan22_vae_path
        if args.wan22_text_encoder_path is not None:
            cfg.text_encoder_path = args.wan22_text_encoder_path
        if args.steps is not None:
            cfg.num_inference_steps = args.steps
        if args.opt_steps is not None:
            cfg.opt_steps = args.opt_steps
        if args.guidance_scale is not None:
            cfg.guidance_scale = args.guidance_scale
        if args.seed is not None:
            cfg.seed = args.seed
        fps = cfg.fps
    else:
        cfg, raw = CogVideoXConfig.from_yaml(cfg_path)
        if args.model_path is not None:
            cfg.model_path = args.model_path
        if args.steps is not None:
            cfg.num_inference_steps = args.steps
        if args.opt_steps is not None:
            cfg.opt_steps = args.opt_steps
        if args.guidance_scale is not None:
            cfg.guidance_scale = args.guidance_scale
        if args.seed is not None:
            cfg.seed = args.seed
        fps = cfg.fps

    ref_frames = load_video_frames(args.ref_video, cfg.num_frames, cfg.width, cfg.height)
    save_video_mp4(ref_frames, str(out_dir / "reference.mp4"), fps=fps)

    # Obtain SAM 2 masks
    if args.masks_npz is not None:
        masks = load_masks_npz(args.masks_npz)
    else:
        prompts = json.loads(Path(args.prompts_json).read_text()) if args.prompts_json else None
        model_raw = raw.get("model", {})
        extractor = SAM2MaskExtractor(
            checkpoint_path=model_raw.get("sam2_checkpoint", "checkpoints/sam2.1-hiera-large/sam2.1_hiera_large.pt"),
            model_cfg=model_raw.get("sam2_config", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        )
        masks, used_prompts = extractor.extract_masks(
            ref_frames, object_prompts=prompts, max_objects=args.max_objects
        )
        extractor.offload()
        save_masks_npz(masks, str(out_dir / "sam2_masks.npz"), prompts=used_prompts)
        save_video_mp4(overlay_masks_on_video(ref_frames, masks), str(out_dir / "reference_masks.mp4"), fps=fps)

    if backbone in ("wan22_i2v", "wan22_t2v"):
        tgt_img = Image.open(args.target_image).convert("RGB") if args.target_image else None
        pipe = Wan22MultiMotionPipeline(cfg)
        target_frames, info = pipe.transfer_motion(
            ref_frames_rgb=ref_frames,
            source_prompt=args.source_prompt,
            target_prompt=args.target_prompt,
            pixel_masks=masks,
            target_image=tgt_img,
            subject_phrases=args.subject_phrases,
        )
    else:
        if not args.target_image:
            raise ValueError("--target_image is required when --backbone cogvideox_i2v.")
        tgt_img = Image.open(args.target_image).convert("RGB")
        pipe = CogVideoXMultiMotionPipeline(cfg)
        target_frames, info = pipe.transfer_motion(
            ref_frames_rgb=ref_frames,
            source_prompt=args.source_prompt,
            target_prompt=args.target_prompt,
            pixel_masks=masks,
            target_image=tgt_img,
            subject_phrases=args.subject_phrases,
        )

    out_video = str(out_dir / f"{backbone}_output.mp4")
    save_video_mp4(target_frames, out_video, fps=fps)

    rows = [
        ("Reference", ref_frames),
        ("SAM 2 Masks", overlay_masks_on_video(ref_frames, masks)),
        (f"MultiMotion ({backbone})", target_frames),
    ]
    save_filmstrip_grid(rows, str(out_dir / f"{backbone}_grid.png"))
    Path(out_dir / f"{backbone}_info.json").write_text(json.dumps(info, indent=2))
    print(f"[done] Saved output video to {out_video} ({info['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
