"""
Training-Free MultiMotion Engine for Wan2.2-TI2V-5B (I2V & Pure T2V).

Core training-free mechanisms:
  1. Decoupled Video-to-Video Attention Transfer on `attn1`:
     - Foreground-masked early Key-only routing (zero Value injection -> zero texture leakage)
     - Direct mid-block Video-to-Video attention logit blending:
       softmax((1 - alpha) * A_gen + alpha * A_ref) @ V_gen
       preserving pure target appearance in V_gen while transferring complex articulated poses
  2. Cross-Attention MDMA on `attn2`: isolates each object's text phrase strictly to its SAM 2 mask tube
  3. Dual Latent Optimization: Occlusion-Aware Decoupled Mask-AMF (Eq. 1 & 10) + Bidirectional MTA-Loss
     with foreground-weighted background gradient scaling (`bg_grad_scale`)
  4. High-order RectPC flow ODE solver (Eq. 11-12, Alg. 1; also supports UniPC / DPM++ / DDIM)
     with native Wan2.2 `expand_timesteps` I2V conditioning (or Pure T2V when `mode="t2v"`) and
     independent i.i.d. Gaussian initial noise required by Wan2.2's 48-channel VAE
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from multimotion.mask_decomposition import compute_decoupled_motion_regions
from multimotion.motion_guidance import (
    amf_from_logits,
    build_cross_frame_key_masks,
    compute_dis_flows_and_camera_scale,
    compute_mask_aware_amf_loss,
    compute_mta_loss,
    compute_video_attention_logits,
    find_phrase_token_indices,
    make_patch_coords,
    prepare_latent_and_patch_masks,
    resize_and_sort_pixel_masks,
)
from multimotion.rectpc_solver import build_solver


DEFAULT_WAN22_NEG_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, "
    "messy background, three legs, many people in the background, walking backwards, human hand, person"
)


def apply_wan_rope(hidden_states: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """Apply Wan 3D rotary position embeddings to (B, L, H, D) query/key tensors."""
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


class Wan22SelfAttnProcessor:
    """
    Training-free `attn1` self-attention processor for Wan2.2-TI2V-5B supporting:
      - Direct Video-to-Video attention logit blending (zero Value texture leakage)
      - Foreground-masked Key routing (never injects reference Values)
      - Q/K capture for Mask-AMF and MTA-Loss latent optimization
    """

    def __init__(self, block_idx: int):
        self.block_idx = block_idx
        self.copy_ref = False
        self.inject_on = False
        self.capture_qk = False
        self.detach_capture = True

        self.logit_alpha_map: Optional[torch.Tensor] = None
        self.has_logit_transfer = False
        self.k_map: Optional[torch.Tensor] = None
        self.has_k = False

        self.saved_q: Optional[torch.Tensor] = None
        self.saved_k: Optional[torch.Tensor] = None
        self.cap_q: Optional[torch.Tensor] = None
        self.cap_k: Optional[torch.Tensor] = None

    def set_logit_alpha(self, alpha_map: Optional[torch.Tensor]) -> None:
        self.logit_alpha_map = alpha_map
        self.has_logit_transfer = alpha_map is not None and float(alpha_map.max().item()) > 1e-5

    def set_k_map(self, k_map: Optional[torch.Tensor]) -> None:
        self.k_map = k_map
        self.has_k = k_map is not None and float(k_map.max().item()) > 1e-5

    def clear_saved(self) -> None:
        self.saved_q = self.saved_k = None

    def clear_capture(self) -> None:
        self.cap_q = self.cap_k = None

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(attn.to_k(encoder_hidden_states)).unflatten(2, (attn.heads, -1))
        value = attn.to_v(encoder_hidden_states).unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            query = apply_wan_rope(query, *rotary_emb)
            key = apply_wan_rope(key, *rotary_emb)

        q = query.transpose(1, 2)  # (B, H, N, D)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)

        if self.copy_ref:
            self.saved_q = q.detach()
            self.saved_k = k.detach()
        elif self.inject_on and self.has_k and self.saved_k is not None:
            m = self.k_map.to(dtype=k.dtype)
            k = m * self.saved_k.to(dtype=k.dtype) + (1.0 - m) * k

        if self.capture_qk:
            if self.detach_capture:
                self.cap_q = q.detach()
                self.cap_k = k.detach()
            else:
                self.cap_q = q
                self.cap_k = k

        if self.inject_on and self.has_logit_transfer and self.saved_q is not None and self.saved_k is not None:
            scale = 1.0 / math.sqrt(q.shape[-1])
            a_gen = torch.matmul(q, k.transpose(-2, -1)) * scale
            with torch.no_grad():
                a_ref = torch.matmul(
                    self.saved_q.to(dtype=q.dtype),
                    self.saved_k.to(dtype=k.dtype).transpose(-2, -1),
                ) * scale
            alpha = self.logit_alpha_map.to(dtype=a_gen.dtype)
            a_mix = (1.0 - alpha) * a_gen + alpha * a_ref
            probs = F.softmax(a_mix.float(), dim=-1).to(dtype=v.dtype)
            out = torch.matmul(probs, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)

        out = out.transpose(1, 2).flatten(2, 3).type_as(hidden_states)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class Wan22CrossAttnMDMAProcessor:
    """`attn2` Cross-Attention MDMA processor isolating each object's text tokens to its SAM 2 tube."""

    def __init__(self):
        self.mdma_active = False
        self.attn_mask: Optional[torch.Tensor] = None  # (1, 1, N_vid, text_len)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        query = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = attn.norm_k(attn.to_k(encoder_hidden_states)).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = attn.to_v(encoder_hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)

        mask = (
            self.attn_mask.to(dtype=query.dtype)
            if (self.mdma_active and self.attn_mask is not None)
            else attention_mask
        )
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).type_as(hidden_states)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


def build_wan22_mdma_mask(
    tokenizer,
    prompt: str,
    text_len: int,
    patch_masks: torch.Tensor,
    subject_phrases: Optional[Sequence[str]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """
    Build additive cross-attention MDMA mask (1, 1, N_vid, text_len) preventing text-to-object
    cross-talk between disjoint subject tubes and background regions.
    """
    if not subject_phrases or len(subject_phrases) < 2 or patch_masks.shape[0] < 2:
        return None
    K = min(len(subject_phrases), int(patch_masks.shape[0]))
    phrase_toks = [find_phrase_token_indices(tokenizer, prompt, p) for p in subject_phrases[:K]]
    if any(len(idxs) == 0 for idxs in phrase_toks):
        return None

    flat_masks = [patch_masks[k].reshape(-1).bool().to(device) for k in range(K)]
    N_vid = flat_masks[0].numel()
    mask = torch.zeros((1, 1, N_vid, text_len), dtype=torch.float32, device=device)

    any_fg = torch.zeros(N_vid, dtype=torch.bool, device=device)
    for m in flat_masks:
        any_fg |= m
    v_bg = ~any_fg
    neg_val = -1e4

    for k in range(K):
        other_fg = torch.zeros(N_vid, dtype=torch.bool, device=device)
        for j in range(K):
            if j != k:
                other_fg |= flat_masks[j]
        exclusive_k = flat_masks[k] & (~other_fg)
        for j in range(K):
            if j != k:
                for ti in phrase_toks[j]:
                    mask[0, 0, exclusive_k, ti] = neg_val
        for ti in phrase_toks[k]:
            mask[0, 0, v_bg, ti] = neg_val
    return mask


@dataclass
class Wan22Config:
    """Configuration for training-free Wan2.2-TI2V-5B MultiMotion (matches `configs/wan22_i2v.yaml`)."""

    # Model paths (supports standard Diffusers dir/HF repo OR optional native shards + separate VAE/UMT5)
    model_path: str = "checkpoints/Wan2.2-TI2V-5B-Diffusers"
    raw_shards_dir: Optional[str] = None
    vae_path: Optional[str] = None
    text_encoder_path: Optional[str] = None
    dtype: str = "bfloat16"
    device: str = "cuda"

    # Mode & Video geometry (height & width must be divisible by 32; num_frames = 4n + 1)
    mode: str = "i2v"  # "i2v" | "t2v"
    num_frames: int = 49
    height: int = 480
    width: int = 704
    fps: int = 16

    # Sampling, Solver & CFG
    solver_name: str = "rectpc"  # "rectpc" (Eq. 11-12, recommended) | "unipc" | "dpm++" | "ddim"
    rectpc_order: int = 3
    midpoint_weight: float = 0.5
    midpoint_min_sigma: float = 0.0
    corrector_mode: str = "lambda_midpoint"
    num_inference_steps: int = 50
    flow_shift: float = 5.0
    guidance_scale: float = 5.0
    negative_prompt: str = DEFAULT_WAN22_NEG_PROMPT
    seed: int = 42

    # Decoupled attn1 motion transfer (Early K-only routing + Mid V2V-Logit Transfer -> zero V texture leak)
    k_blocks: List[int] = field(default_factory=lambda: [0, 1, 2])
    k_fg: float = 0.85
    v2v_blocks: List[int] = field(default_factory=lambda: [4, 6, 8, 10, 12, 14, 16, 18, 20])
    alpha_fg: float = 0.80
    bg_ratio: float = 0.65
    f0_keep: bool = True
    inj_end_step: int = 18
    mdma_end_step: int = 30

    # Dual latent optimization: Occlusion-Aware Decoupled Mask-AMF (Eq. 1 & 10) + Bidirectional MTA-Loss
    amf_blocks: List[int] = field(default_factory=lambda: [14, 18])
    amf_end_step: int = 14
    opt_steps: int = 3
    lr_start: float = 0.003
    lr_end: float = 0.0008
    w_amf: float = 1.0
    w_mta: float = 3.5
    bidir_mta: bool = True
    amf_temp: float = 2.0
    bg_grad_scale: float = 0.25
    grad_clip_norm: float = 1.5
    mask_threshold: float = 0.35
    occlusion_alpha: float = 2.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tuple["Wan22Config", Dict[str, Any]]:
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls()
        m = raw.get("model", {})
        v = raw.get("video", {})
        s = raw.get("sampling", {})
        g = raw.get("guidance", {})

        for k in ("model_path", "raw_shards_dir", "vae_path", "text_encoder_path", "dtype", "device"):
            if k in m:
                setattr(cfg, k, m[k])
        for k in ("mode", "num_frames", "height", "width", "fps"):
            if k in v:
                setattr(cfg, k, v[k])
        for k in (
            "solver_name", "rectpc_order", "midpoint_weight", "midpoint_min_sigma", "corrector_mode",
            "num_inference_steps", "flow_shift", "guidance_scale", "negative_prompt", "seed",
        ):
            if k in s:
                setattr(cfg, k, s[k])
        for k in (
            "k_blocks", "k_fg", "v2v_blocks", "alpha_fg", "bg_ratio", "f0_keep",
            "inj_end_step", "mdma_end_step", "amf_blocks", "amf_end_step",
            "opt_steps", "lr_start", "lr_end", "w_amf", "w_mta", "bidir_mta",
            "amf_temp", "bg_grad_scale", "grad_clip_norm", "mask_threshold",
            "occlusion_alpha",
        ):
            if k in g:
                val = g[k]
                if k in ("k_blocks", "v2v_blocks", "amf_blocks") and val is not None:
                    val = list(val)
                setattr(cfg, k, val)
        return cfg, raw


def _forward_partial_wan22(
    transformer,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    max_block_idx: int,
    use_ckpt: bool = False,
) -> torch.Tensor:
    rotary_emb = transformer.rope(hidden_states)
    hs = transformer.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
    if timestep.ndim == 2:
        ts_seq_len = timestep.shape[1]
        ts_in = timestep.flatten()
    else:
        ts_seq_len = None
        ts_in = timestep
    _, timestep_proj, enc_hs, _ = transformer.condition_embedder(
        ts_in, encoder_hidden_states, None, timestep_seq_len=ts_seq_len
    )
    if ts_seq_len is not None:
        timestep_proj = timestep_proj.unflatten(2, (6, -1))
    else:
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
    for i in range(max_block_idx + 1):
        blk = transformer.blocks[i]
        if use_ckpt and torch.is_grad_enabled() and i < max_block_idx:
            hs = torch.utils.checkpoint.checkpoint(blk, hs, enc_hs, timestep_proj, rotary_emb, use_reentrant=False)
        else:
            hs = blk(hs, enc_hs, timestep_proj, rotary_emb)
    return hs


class Wan22MultiMotionPipeline:
    """Training-Free Multi-Subject Motion Transfer Pipeline on Wan2.2-TI2V-5B (I2V & T2V)."""

    def __init__(self, cfg: Wan22Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
        self.transformer = None
        self.vae = None
        self.text_encoder = None
        self.tokenizer = None

    def load_models(self) -> None:
        if self.transformer is not None:
            return
        from diffusers import AutoencoderKLWan, WanTransformer3DModel
        from transformers import AutoTokenizer, UMT5EncoderModel

        cfg = self.cfg
        if cfg.raw_shards_dir:
            from accelerate import init_empty_weights
            from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
            from safetensors.torch import load_file

            shards_dir = Path(cfg.raw_shards_dir)
            shards = sorted(shards_dir.glob("diffusion_pytorch_model-*-of-*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No Wan2.2 transformer shards found in {shards_dir}")
            tr_cfg = dict(
                patch_size=(1, 2, 2), num_attention_heads=24, attention_head_dim=128,
                in_channels=48, out_channels=48, text_dim=4096, freq_dim=256, ffn_dim=14336,
                num_layers=30, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
                eps=1e-6, image_dim=None, added_kv_proj_dim=None, rope_max_seq_len=1024,
            )
            ckpt = {}
            for p in shards:
                ckpt.update({k: v.to(self.dtype) for k, v in load_file(str(p)).items()})
            with init_empty_weights(include_buffers=False):
                tr = WanTransformer3DModel(**tr_cfg)
            tr.load_state_dict(convert_wan_transformer_to_diffusers(ckpt), strict=True, assign=True)
            del ckpt
            self.transformer = tr.eval().requires_grad_(False).to(self.device)
        else:
            self.transformer = (
                WanTransformer3DModel.from_pretrained(cfg.model_path, subfolder="transformer", torch_dtype=self.dtype)
                .eval()
                .requires_grad_(False)
                .to(self.device)
            )

        vae_src = cfg.vae_path or cfg.model_path
        vae_is_direct = Path(vae_src).exists() and (Path(vae_src) / "config.json").exists()
        vae_kwargs = {"torch_dtype": torch.float32}
        if not vae_is_direct:
            vae_kwargs["subfolder"] = "vae"
        self.vae = AutoencoderKLWan.from_pretrained(vae_src, **vae_kwargs).eval().requires_grad_(False).to(self.device)

        te_src = cfg.text_encoder_path or cfg.model_path
        te_is_direct = Path(te_src).exists() and (Path(te_src) / "config.json").exists()
        tok_is_direct = Path(te_src).exists() and (Path(te_src) / "tokenizer_config.json").exists()
        te_sub = {} if te_is_direct else {"subfolder": "text_encoder"}
        tok_sub = {} if tok_is_direct else {"subfolder": "tokenizer"}
        self.text_encoder = UMT5EncoderModel.from_pretrained(te_src, torch_dtype=self.dtype, **te_sub).eval().requires_grad_(False).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(te_src, **tok_sub)

    def _encode_prompt(self, prompt: str, max_len: int = 512) -> torch.Tensor:
        inp = self.tokenizer(
            [prompt],
            padding="max_length",
            max_length=max_len,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids = inp.input_ids.to(self.device)
        mask = inp.attention_mask.to(self.device)
        with torch.no_grad():
            emb = self.text_encoder(ids, mask).last_hidden_state
        seq_len = int(mask.gt(0).sum(dim=1).item())
        out = torch.zeros((1, max_len, emb.shape[-1]), device=self.device, dtype=self.dtype)
        out[:, :seq_len] = emb[:, :seq_len].to(dtype=self.dtype)
        return out

    def transfer_motion(
        self,
        ref_frames_rgb: np.ndarray,
        source_prompt: str,
        target_prompt: str,
        pixel_masks: np.ndarray,
        target_image: Optional[Image.Image] = None,
        subject_phrases: Optional[Sequence[str]] = None,
        override_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute training-free multi-object motion transfer on Wan2.2-TI2V-5B.

        Args:
          ref_frames_rgb: (T, H, W, 3) uint8 reference video frames
          source_prompt: reference video prompt
          target_prompt: target video prompt
          pixel_masks: (K, T_m, H_m, W_m) bool SAM 2 object masks
          target_image: PIL RGB target first frame (required when mode='i2v')
          subject_phrases: optional tuple/list of per-object text phrases aligned left-to-right for MDMA
          override_cfg: optional per-call config field overrides

        Returns:
          (frames_rgb uint8 (T, H, W, 3), info dict)
        """
        self.load_models()
        t_start = time.time()
        cfg = copy.deepcopy(self.cfg)
        if override_cfg:
            for k, v in override_cfg.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)

        mode = cfg.mode
        if mode == "i2v" and target_image is None:
            raise ValueError("Wan22MultiMotionPipeline(mode='i2v') requires `target_image` (PIL.Image).")

        nframes, height, width = cfg.num_frames, cfg.height, cfg.width
        if (nframes - 1) % 4 != 0:
            raise ValueError(f"Wan2.2 requires num_frames = 4n + 1, got {nframes}")
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(f"Wan2.2 requires height & width divisible by 32, got {height}x{width}")

        # Resample reference frames to (nframes, height, width)
        import cv2
        idxs = np.linspace(0, len(ref_frames_rgb) - 1, nframes).round().astype(int)
        ref_frames = np.stack(
            [cv2.resize(ref_frames_rgb[i], (width, height), interpolation=cv2.INTER_AREA) for i in idxs],
            axis=0,
        )
        masks_px = resize_and_sort_pixel_masks(pixel_masks, nframes, height, width, sort_left_to_right=True)
        K = masks_px.shape[0]

        # Encode text prompts (offload UMT5 to CPU during diffusion to save VRAM)
        self.text_encoder.to(self.device)
        src_embeds = self._encode_prompt(source_prompt)
        tgt_embeds = self._encode_prompt(target_prompt)
        neg_embeds = self._encode_prompt(cfg.negative_prompt)
        text_len = int(tgt_embeds.shape[1])
        self.text_encoder.to("cpu")
        torch.cuda.empty_cache()

        # Encode reference video & optional target first frame via 48-channel Wan2.2 VAE
        lat_mean = torch.tensor(self.vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
        lat_std = torch.tensor(self.vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
        ref_t = torch.from_numpy(ref_frames).float().permute(3, 0, 1, 2).unsqueeze(0).to(self.device) / 127.5 - 1.0

        with torch.no_grad():
            z_ref = ((self.vae.encode(ref_t).latent_dist.mode() - lat_mean) / lat_std).to(dtype=self.dtype)
            if mode == "i2v":
                tgt_pil = target_image.convert("RGB").resize((width, height), Image.BICUBIC)
                tgt_f0 = torch.from_numpy(np.array(tgt_pil)).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(self.device) / 127.5 - 1.0
                z_tgt_f0 = ((self.vae.encode(tgt_f0).latent_dist.mode() - lat_mean) / lat_std).to(dtype=self.dtype)
                z_ref_f0 = ((self.vae.encode(ref_t[:, :, :1]).latent_dist.mode() - lat_mean) / lat_std).to(dtype=self.dtype)
            else:
                z_tgt_f0 = z_ref_f0 = None

        _, C_lat, F_lat, H_lat, W_lat = z_ref.shape
        h_p, w_p = H_lat // 2, W_lat // 2
        S = h_p * w_p
        N_vid = F_lat * S

        first_frame_mask = torch.ones((1, 1, F_lat, H_lat, W_lat), device=self.device, dtype=self.dtype)
        tgt_cond = ref_cond = None
        if mode == "i2v":
            first_frame_mask[:, :, 0] = 0.0
            tgt_cond = torch.zeros_like(z_ref)
            tgt_cond[:, :, :1] = z_tgt_f0
            ref_cond = torch.zeros_like(z_ref)
            ref_cond[:, :, :1] = z_ref_f0

        def pack_in_and_ts(x_lat: torch.Tensor, cond: Optional[torch.Tensor], t_scalar: torch.Tensor):
            if mode == "i2v":
                x_in = (1.0 - first_frame_mask) * cond + first_frame_mask * x_lat
                temp_ts = (first_frame_mask[0, 0, :, ::2, ::2].float() * t_scalar.float()).flatten().unsqueeze(0)
                return x_in.to(dtype=self.dtype), temp_ts.to(device=self.device)
            return x_lat.to(dtype=self.dtype), t_scalar.expand(1).to(device=self.device)

        masks_lat_np, patch_masks_tight, patch_masks_dil = prepare_latent_and_patch_masks(
            masks_px, F_lat, H_lat, W_lat, h_p, w_p, self.device, threshold=cfg.mask_threshold
        )
        _, cam_scale, bg_p85 = compute_dis_flows_and_camera_scale(
            ref_frames, masks_px, F_lat, H_lat, W_lat, flow_hw=(240, 352)
        )

        fg_patch = patch_masks_dil.any(dim=0).reshape(1, 1, N_vid, 1).float().to(self.device)
        bg_patch = 1.0 - fg_patch

        def make_map(w_fg: float, w_bg: float, zero_f0: bool = False) -> Optional[torch.Tensor]:
            if w_fg <= 1e-5 and w_bg <= 1e-5:
                return None
            m = fg_patch * w_fg + bg_patch * w_bg
            if zero_f0:
                m = m.clone()
                m[:, :, :S, :] = 0.0
            return m

        mdma_mask = build_wan22_mdma_mask(
            self.tokenizer, target_prompt, text_len, patch_masks_dil, subject_phrases, self.device
        )

        # Install attention processors
        s_procs: List[Wan22SelfAttnProcessor] = []
        c_procs: List[Wan22CrossAttnMDMAProcessor] = []
        inj_all = sorted(set(cfg.v2v_blocks + cfg.k_blocks))
        for b_idx, blk in enumerate(self.transformer.blocks):
            sp = Wan22SelfAttnProcessor(b_idx)
            if b_idx in cfg.v2v_blocks:
                sp.set_logit_alpha(make_map(cfg.alpha_fg, cfg.alpha_fg * cfg.bg_ratio * cam_scale, zero_f0=cfg.f0_keep))
            if b_idx in cfg.k_blocks:
                k_bg = cfg.k_fg * max(cfg.bg_ratio * cam_scale, 0.25 * cam_scale)
                sp.set_k_map(make_map(cfg.k_fg, k_bg, zero_f0=False))
            blk.attn1.set_processor(sp)
            s_procs.append(sp)

            cp = Wan22CrossAttnMDMAProcessor()
            cp.attn_mask = mdma_mask
            blk.attn2.set_processor(cp)
            c_procs.append(cp)

        def set_mdma(on: bool):
            for cp in c_procs:
                cp.mdma_active = on

        def set_inject(on: bool):
            for b in inj_all:
                s_procs[b].inject_on = on

        coords = make_patch_coords(h_p, w_p, self.device)
        m_tight_flat = patch_masks_tight.reshape(K, F_lat, S)
        m_dil_flat = patch_masks_dil.reshape(K, F_lat, S)
        m0_dil_flat = patch_masks_dil[:, 0].reshape(K, S).float()
        bg_tight_flat = ~m_tight_flat.any(dim=0)
        bg0_mask_flat = (~m_tight_flat[:, 0].any(dim=0)).float()

        # Motion Region Decoupling (Eq. 1), Key-side M_cross^{i,j} (Eq. 3), & Occlusion Decay (Eq. 10)
        decoupled_masks, occ_iou = compute_decoupled_motion_regions(m_tight_flat)
        obj_key_masks, bg_key_mask = build_cross_frame_key_masks(m_tight_flat, m_dil_flat, bg_tight_flat)
        occ_weights = (
            torch.exp(-cfg.occlusion_alpha * occ_iou).to(device=self.device, dtype=torch.float32)
            if cfg.occlusion_alpha > 0.0
            else None
        )

        # Extract reference Mask-aware AMF at t = 0 (Eq. 2-5)
        amf_blocks = list(cfg.amf_blocks)
        max_amf_b = max(amf_blocks) if amf_blocks else 0
        set_mdma(False)
        set_inject(False)
        for b in amf_blocks:
            s_procs[b].capture_qk = True
            s_procs[b].detach_capture = True
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            x_r0, ts_r0 = pack_in_and_ts(z_ref, ref_cond, torch.tensor(0.0, device=self.device))
            _forward_partial_wan22(self.transformer, x_r0, ts_r0, src_embeds, max_amf_b, use_ckpt=False)

        ref_obj_amfs, ref_bg_amfs, obj_active_masks, bg_active_masks = {}, {}, {}, {}
        for b in amf_blocks:
            lg = compute_video_attention_logits(s_procs[b].cap_q, s_procs[b].cap_k, F_lat, S)
            obj_amfs_b, obj_act_b = [], []
            for k in range(K):
                ramf_k = amf_from_logits(
                    lg, coords, temp=cfg.amf_temp, argmax=True, key_mask=obj_key_masks[k]
                ).detach()
                obj_amfs_b.append(ramf_k)
                obj_act_b.append(decoupled_masks[k] & (torch.norm(ramf_k, dim=-1) > 0))
            ramf_bg = amf_from_logits(
                lg, coords, temp=cfg.amf_temp, argmax=True, key_mask=bg_key_mask
            ).detach()
            ref_obj_amfs[b] = obj_amfs_b
            ref_bg_amfs[b] = ramf_bg
            obj_active_masks[b] = obj_act_b
            bg_active_masks[b] = bg_tight_flat.unsqueeze(1).expand(F_lat, F_lat, S) & (torch.norm(ramf_bg, dim=-1) > 0)
            s_procs[b].capture_qk = False
            s_procs[b].clear_capture()

        # Build unified flow ODE solver (default: MultiMotion RectPC Eq. 11-12; also supports unipc / dpm++ / ddim)
        solver_key = cfg.solver_name.lower().strip()
        solver = build_solver(
            solver_key,
            num_inference_steps=cfg.num_inference_steps,
            flow_shift=cfg.flow_shift,
            rectpc_order=cfg.rectpc_order,
            midpoint_weight=cfg.midpoint_weight,
            corrector_mode=cfg.corrector_mode,
            midpoint_min_sigma=cfg.midpoint_min_sigma,
        )
        timesteps = solver.reset(direction="denoise", num_inference_steps=cfg.num_inference_steps)

        gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        init_noise = torch.randn((1, C_lat, F_lat, H_lat, W_lat), generator=gen, device=self.device, dtype=self.dtype)
        latents = init_noise.clone()

        lr_sched = np.linspace(cfg.lr_start, cfg.lr_end, max(cfg.amf_end_step + 1, 1))
        max_inj_b = max(inj_all) if inj_all else -1
        fg_lat_mask = torch.from_numpy(masks_lat_np.any(axis=0)).to(device=self.device, dtype=torch.float32).view(1, 1, F_lat, H_lat, W_lat)
        scaler = torch.amp.GradScaler("cuda")
        loss_history: List[Dict[str, float]] = []

        def capture_ref_at(t_float: float) -> None:
            sigma = float(t_float) / 1000.0
            t_tensor = torch.tensor(t_float, device=self.device, dtype=torch.float32)
            set_mdma(False)
            set_inject(False)
            for b in inj_all:
                s_procs[b].copy_ref = True
            noisy_ref = (1.0 - sigma) * z_ref.float() + sigma * init_noise.float()
            x_ref_in, ts_ref = pack_in_and_ts(noisy_ref.to(dtype=self.dtype), ref_cond, t_tensor)
            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                _forward_partial_wan22(self.transformer, x_ref_in, ts_ref, src_embeds, max_inj_b, use_ckpt=False)
            for b in inj_all:
                s_procs[b].copy_ref = False

        def eval_velocity_cfg(x_state: torch.Tensor, t_float: float, mdma_on: bool, inj_on: bool, recapture_ref: bool = False) -> torch.Tensor:
            if inj_on and recapture_ref:
                capture_ref_at(t_float)
            t_tensor = torch.tensor(t_float, device=self.device, dtype=torch.float32)
            x_in, ts_in = pack_in_and_ts(x_state, tgt_cond, t_tensor)
            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                set_mdma(mdma_on)
                set_inject(inj_on)
                pred_cond = self.transformer(
                    hidden_states=x_in, timestep=ts_in, encoder_hidden_states=tgt_embeds, return_dict=False
                )[0].float()
                set_mdma(False)
                set_inject(False)
                pred_uncond = self.transformer(
                    hidden_states=x_in, timestep=ts_in, encoder_hidden_states=neg_embeds, return_dict=False
                )[0].float()
            return pred_uncond + cfg.guidance_scale * (pred_cond - pred_uncond)

        for i, t_raw in enumerate(timesteps):
            t_float = float(t_raw.item()) if torch.is_tensor(t_raw) else float(t_raw)
            t_tensor = torch.tensor(t_float, device=self.device, dtype=torch.float32)
            inj_on = len(inj_all) > 0 and i <= cfg.inj_end_step
            opt_on = len(amf_blocks) > 0 and i <= cfg.amf_end_step and cfg.opt_steps > 0
            mdma_on = i <= cfg.mdma_end_step

            if inj_on:
                capture_ref_at(t_float)

            if opt_on:
                lr = float(lr_sched[i])
                opt_x = latents.clone().detach().float().requires_grad_(True)
                optimizer = torch.optim.Adam([opt_x], lr=lr)
                set_mdma(mdma_on)
                set_inject(inj_on)
                for b in amf_blocks:
                    s_procs[b].capture_qk = True
                    s_procs[b].detach_capture = False

                last_amf = last_mta = 0.0
                for _ in range(cfg.opt_steps):
                    optimizer.zero_grad()
                    with torch.autocast("cuda", dtype=self.dtype):
                        x_opt_in, ts_opt = pack_in_and_ts(opt_x, tgt_cond, t_tensor)
                        _forward_partial_wan22(self.transformer, x_opt_in, ts_opt, tgt_embeds, max_amf_b, use_ckpt=True)
                    tot_amf = opt_x.new_tensor(0.0)
                    tot_mta = opt_x.new_tensor(0.0)
                    for b in amf_blocks:
                        lg = compute_video_attention_logits(s_procs[b].cap_q, s_procs[b].cap_k, F_lat, S)
                        if cfg.w_amf > 0:
                            tot_amf = tot_amf + compute_mask_aware_amf_loss(
                                lg,
                                coords,
                                ref_obj_amfs[b],
                                ref_bg_amfs[b],
                                obj_active_masks[b],
                                bg_active_masks[b],
                                obj_key_masks,
                                bg_key_mask,
                                temp=cfg.amf_temp,
                                cam_scale=cam_scale,
                                occlusion_weights=occ_weights,
                            )
                        if cfg.w_mta > 0:
                            tot_mta = tot_mta + compute_mta_loss(
                                lg, m_tight_flat, m0_dil_flat, bg_tight_flat, bg0_mask_flat,
                                temp=cfg.amf_temp, bidirectional=cfg.bidir_mta,
                            )
                        s_procs[b].clear_capture()
                    tot_amf = tot_amf / len(amf_blocks)
                    tot_mta = tot_mta / len(amf_blocks)
                    total_loss = cfg.w_amf * tot_amf + cfg.w_mta * tot_mta
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    if cfg.bg_grad_scale < 0.999 and opt_x.grad is not None:
                        opt_x.grad.mul_(fg_lat_mask + (1.0 - fg_lat_mask) * cfg.bg_grad_scale)
                    torch.nn.utils.clip_grad_norm_([opt_x], cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    last_amf, last_mta = float(tot_amf.item()), float(tot_mta.item())

                for b in amf_blocks:
                    s_procs[b].capture_qk = False
                    s_procs[b].clear_capture()
                latents = opt_x.detach().to(dtype=self.dtype)
                loss_history.append({"step": i, "t": t_float, "amf": last_amf, "mta": last_mta})

            v_pred = eval_velocity_cfg(latents, t_float, mdma_on=mdma_on, inj_on=inj_on, recapture_ref=False)
            mid_fn = lambda xm, tm: eval_velocity_cfg(xm, tm, mdma_on=mdma_on, inj_on=inj_on, recapture_ref=True)
            latents = solver.step(v_pred, latents.float(), model_fn=mid_fn).to(dtype=self.dtype)

        if mode == "i2v":
            latents = (1.0 - first_frame_mask) * tgt_cond + first_frame_mask * latents

        for sp in s_procs:
            sp.clear_saved()
            sp.clear_capture()

        with torch.no_grad():
            dec = self.vae.decode(latents.float() * lat_std + lat_mean).sample[0]
        frames_rgb = ((dec.clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)

        info = {
            "backbone": "wan2.2-ti2v-5b",
            "mode": mode,
            "solver_name": solver_key,
            "num_frames": int(frames_rgb.shape[0]),
            "height": int(frames_rgb.shape[1]),
            "width": int(frames_rgb.shape[2]),
            "cam_scale": cam_scale,
            "bg_flow_p85": bg_p85,
            "max_occlusion_iou": float(occ_iou.max().item()),
            "mdma_enabled": mdma_mask is not None,
            "elapsed_sec": time.time() - t_start,
            "loss_history": loss_history,
        }
        return frames_rgb, info
