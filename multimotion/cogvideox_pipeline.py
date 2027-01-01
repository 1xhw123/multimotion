"""
Training-Free MultiMotion Engine for CogVideoX-5B-I2V.

Core training-free mechanisms:
  1. Foreground-Masked Early Attention Injection (`v_bg = 0`, `f0_keep = True`, auto `cam_scale`)
     so background appearance never leaks from the reference video while camera panning is preserved
  2. Exact Zero-Overhead Block-Flash MDMA: disjoint query-partition SDPA preserving full
     FlashAttention speed while isolating Obj0 text <-> Obj1 video tube and vice versa
  3. High-Resolution Chained DIS Optical Flow + SAM 2 Mask-Guided Warped Gaussian Noise
     preserving exact N(0, 1) marginal variance
  4. Dual Latent Optimization: Per-Object Area-Normalized Mask-AMF + MTA-Loss
     pulling frame f>0 subject silhouettes directly from frame-0 target object regions
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from multimotion.mask_decomposition import compute_decoupled_motion_regions
from multimotion.motion_guidance import (
    amf_from_logits,
    build_cross_frame_key_masks,
    build_warped_gaussian_noise,
    compute_dis_flows_and_camera_scale,
    compute_mask_aware_amf_loss,
    compute_mta_loss,
    compute_video_attention_logits,
    find_phrase_token_indices,
    make_patch_coords,
    prepare_latent_and_patch_masks,
    resize_and_sort_pixel_masks,
)


class CogVideoXMotionProcessor:
    """
    Training-free CogVideoX joint-attention processor supporting:
      - Foreground-masked Q/K/V injection (per-token maps `(1, 1, N_vid, 1)`)
      - Exact Block-Flash MDMA via disjoint SDPA partitions (no dense O(N^2) mask!)
      - Video Q/K capture for Mask-AMF and MTA-Loss optimization
    """

    def __init__(self, block_idx: int):
        self.block_idx = block_idx
        self.copy_qkv = False
        self.inject_qkv = False
        self.capture_qk = False
        self.detach_capture = True
        self.mdma_active = False

        self.q_map: Optional[torch.Tensor] = None
        self.k_map: Optional[torch.Tensor] = None
        self.v_map: Optional[torch.Tensor] = None
        self.has_q = False
        self.has_k = False
        self.has_v = False

        self.saved_q: Optional[torch.Tensor] = None
        self.saved_k: Optional[torch.Tensor] = None
        self.saved_v: Optional[torch.Tensor] = None
        self.cap_q: Optional[torch.Tensor] = None
        self.cap_k: Optional[torch.Tensor] = None
        self.mdma_parts: Optional[Dict[str, List]] = None

    def set_maps(
        self,
        q_map: Optional[torch.Tensor],
        k_map: Optional[torch.Tensor],
        v_map: Optional[torch.Tensor],
    ) -> None:
        self.q_map = q_map
        self.k_map = k_map
        self.v_map = v_map
        self.has_q = q_map is not None and float(q_map.max().item()) > 1e-5
        self.has_k = k_map is not None and float(k_map.max().item()) > 1e-5
        self.has_v = v_map is not None and float(v_map.max().item()) > 1e-5

    def clear_capture(self) -> None:
        self.cap_q = self.cap_k = None

    def clear_saved(self) -> None:
        self.saved_q = self.saved_k = self.saved_v = None

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        from diffusers.models.embeddings import apply_rotary_emb

        text_seq_length = encoder_hidden_states.size(1)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        batch_size = hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if image_rotary_emb is not None:
            q_v = apply_rotary_emb(query[:, :, text_seq_length:], image_rotary_emb)
            k_v = apply_rotary_emb(key[:, :, text_seq_length:], image_rotary_emb)
            query = torch.cat([query[:, :, :text_seq_length], q_v], dim=2)
            key = torch.cat([key[:, :, :text_seq_length], k_v], dim=2)

        if self.copy_qkv:
            self.saved_q = query[:, :, text_seq_length:].detach()
            self.saved_k = key[:, :, text_seq_length:].detach()
            self.saved_v = value[:, :, text_seq_length:].detach()
        elif self.inject_qkv and self.saved_k is not None:
            if self.has_q and self.saved_q is not None:
                m = self.q_map.to(dtype=query.dtype)
                qv = m * self.saved_q.to(dtype=query.dtype) + (1.0 - m) * query[:, :, text_seq_length:]
                query = torch.cat([query[:, :, :text_seq_length], qv], dim=2)
            if self.has_k and self.saved_k is not None:
                m = self.k_map.to(dtype=key.dtype)
                kv = m * self.saved_k.to(dtype=key.dtype) + (1.0 - m) * key[:, :, text_seq_length:]
                key = torch.cat([key[:, :, :text_seq_length], kv], dim=2)
            if self.has_v and self.saved_v is not None:
                m = self.v_map.to(dtype=value.dtype)
                vv = m * self.saved_v.to(dtype=value.dtype) + (1.0 - m) * value[:, :, text_seq_length:]
                value = torch.cat([value[:, :, :text_seq_length], vv], dim=2)

        if self.capture_qk:
            qv_c = query[:, :, text_seq_length:]
            kv_c = key[:, :, text_seq_length:]
            if self.detach_capture:
                self.cap_q = qv_c.detach()
                self.cap_k = kv_c.detach()
            else:
                self.cap_q = qv_c
                self.cap_k = kv_c

        if self.mdma_active and self.mdma_parts is not None and attention_mask is None:
            out_buf = None
            for q_idx, k_idx in self.mdma_parts["groups"]:
                if q_idx.numel() == 0:
                    continue
                q_sub = query[:, :, q_idx, :]
                if k_idx is None:
                    o_sub = F.scaled_dot_product_attention(q_sub, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
                else:
                    o_sub = F.scaled_dot_product_attention(
                        q_sub, key[:, :, k_idx, :], value[:, :, k_idx, :], attn_mask=None, dropout_p=0.0, is_causal=False
                    )
                if out_buf is None:
                    out_buf = torch.empty(query.shape, device=query.device, dtype=o_sub.dtype)
                out_buf[:, :, q_idx, :] = o_sub
            hidden_states = out_buf
        else:
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        encoder_hidden_states, hidden_states = hidden_states.split(
            [text_seq_length, hidden_states.size(1) - text_seq_length], dim=1
        )
        return hidden_states, encoder_hidden_states


def build_cogvideox_mdma_parts(
    tokenizer,
    prompt: str,
    text_len: int,
    patch_masks: torch.Tensor,
    subject_phrases: Optional[Sequence[str]],
    device: torch.device,
) -> Optional[Dict[str, List]]:
    """
    Build exact disjoint query partitions for zero-overhead Block-Flash MDMA in CogVideoX joint attention.
    Supports K >= 2 objects cleanly without materializing any dense (N, N) attention mask.
    """
    if not subject_phrases or len(subject_phrases) < 2 or patch_masks.shape[0] < 2:
        return None
    K = min(len(subject_phrases), int(patch_masks.shape[0]))
    phrase_toks = [find_phrase_token_indices(tokenizer, prompt, p) for p in subject_phrases[:K]]
    if any(len(idxs) == 0 for idxs in phrase_toks):
        return None

    flat_masks = [patch_masks[k].reshape(-1).bool().to(device) for k in range(K)]
    N_vid = flat_masks[0].numel()
    total = text_len + N_vid

    is_tk = []
    any_t_subj = torch.zeros(total, dtype=torch.bool, device=device)
    for k in range(K):
        tk = torch.zeros(total, dtype=torch.bool, device=device)
        tk[phrase_toks[k]] = True
        is_tk.append(tk)
        any_t_subj |= tk

    is_trest = torch.zeros(total, dtype=torch.bool, device=device)
    is_trest[:text_len] = ~any_t_subj[:text_len]

    is_vk = []
    fg_count = torch.zeros(N_vid, dtype=torch.int32, device=device)
    for k in range(K):
        fg_count += flat_masks[k].int()
    is_vov = torch.zeros(total, dtype=torch.bool, device=device)
    is_vov[text_len:] = fg_count > 1
    is_vbg = torch.zeros(total, dtype=torch.bool, device=device)
    is_vbg[text_len:] = fg_count == 0

    for k in range(K):
        vk = torch.zeros(total, dtype=torch.bool, device=device)
        vk[text_len:] = flat_masks[k] & (fg_count == 1)
        is_vk.append(vk)

    groups = []
    for k in range(K):
        other_t = any_t_subj & (~is_tk[k])
        other_v = torch.zeros(total, dtype=torch.bool, device=device)
        for j in range(K):
            if j != k:
                other_v |= is_vk[j]
        # Subject-k text attends to everything except other subjects' text and exclusive video tubes
        groups.append((torch.where(is_tk[k])[0], torch.where(~(other_t | other_v))[0]))
        # Exclusive subject-k video attends to everything except other subjects' text
        groups.append((torch.where(is_vk[k])[0], torch.where(~other_t)[0]))

    # Background video attends to everything except subject-specific text tokens
    groups.append((torch.where(is_vbg)[0], torch.where(~any_t_subj)[0]))
    # Shared text tokens + overlapping video patches attend to all
    groups.append((torch.where(is_trest | is_vov)[0], None))
    return {"groups": groups}


@dataclass
class CogVideoXConfig:
    """Configuration for training-free CogVideoX-5B-I2V MultiMotion (matches `configs/cogvideox_i2v.yaml`)."""

    model_path: str = "checkpoints/CogVideoX-5b-I2V"
    dtype: str = "bfloat16"
    device: str = "cuda"

    num_frames: int = 49
    height: int = 480
    width: int = 720
    fps: int = 8

    num_inference_steps: int = 50
    guidance_scale: float = 6.0
    negative_prompt: str = ""
    seed: int = 42

    # Foreground-masked early K/V injection (v_bg = 0 always, f0_keep preserves target frame 0)
    inj_blocks: List[int] = field(default_factory=lambda: [0, 1])
    k_fg: float = 1.0
    v_fg: float = 0.35
    bg_k_ratio: float = 0.70
    f0_keep: bool = True
    inj_end_step: int = 12
    mdma_end_step: int = 25

    # High-res DIS optical flow + SAM 2 mask-guided warped Gaussian noise
    warp_rho: float = 0.85
    mask_warp: bool = True

    # Dual latent optimization: Occlusion-Aware Decoupled Mask-AMF (Eq. 1, 3, 10) + MTA-Loss
    amf_blocks: List[int] = field(default_factory=lambda: [16, 20])
    amf_end_step: int = 16
    opt_steps: int = 5
    lr_start: float = 0.0075
    lr_end: float = 0.0025
    w_amf: float = 1.0
    w_mta: float = 3.5
    bidir_mta: bool = False
    amf_temp: float = 2.0
    bg_grad_scale: float = 0.90
    grad_clip_norm: float = 1.5
    mask_threshold: float = 0.35
    occlusion_alpha: float = 2.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tuple["CogVideoXConfig", Dict[str, Any]]:
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls()
        m = raw.get("model", {})
        v = raw.get("video", {})
        s = raw.get("sampling", {})
        g = raw.get("guidance", {})

        for k in ("model_path", "dtype", "device"):
            if k in m:
                setattr(cfg, k, m[k])
        for k in ("num_frames", "height", "width", "fps"):
            if k in v:
                setattr(cfg, k, v[k])
        for k in ("num_inference_steps", "guidance_scale", "negative_prompt", "seed"):
            if k in s:
                setattr(cfg, k, s[k])
        for k in (
            "inj_blocks", "k_fg", "v_fg", "bg_k_ratio", "f0_keep",
            "inj_end_step", "mdma_end_step", "warp_rho", "mask_warp",
            "amf_blocks", "amf_end_step", "opt_steps", "lr_start", "lr_end",
            "w_amf", "w_mta", "bidir_mta", "amf_temp", "bg_grad_scale",
            "grad_clip_norm", "mask_threshold", "occlusion_alpha",
        ):
            if k in g:
                val = g[k]
                if k in ("inj_blocks", "amf_blocks") and val is not None:
                    val = list(val)
                setattr(cfg, k, val)
        return cfg, raw


def _forward_partial_cogvideox(
    tr,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    image_rotary_emb,
    max_block_idx: int,
    use_ckpt: bool = False,
):
    t_emb = tr.time_proj(timestep).to(dtype=hidden_states.dtype)
    emb = tr.time_embedding(t_emb, None)
    hs = tr.patch_embed(encoder_hidden_states, hidden_states)
    hs = tr.embedding_dropout(hs)
    text_seq_length = encoder_hidden_states.shape[1]
    enc_hs = hs[:, :text_seq_length]
    vid_hs = hs[:, text_seq_length:]
    for i in range(max_block_idx + 1):
        blk = tr.transformer_blocks[i]
        if use_ckpt and torch.is_grad_enabled() and i < max_block_idx:
            vid_hs, enc_hs = torch.utils.checkpoint.checkpoint(
                blk, vid_hs, enc_hs, emb, image_rotary_emb, use_reentrant=False
            )
        else:
            vid_hs, enc_hs = blk(
                hidden_states=vid_hs,
                encoder_hidden_states=enc_hs,
                temb=emb,
                image_rotary_emb=image_rotary_emb,
            )
    return vid_hs, enc_hs


class CogVideoXMultiMotionPipeline:
    """Training-Free Multi-Subject Motion Transfer Pipeline on CogVideoX-5B-I2V."""

    def __init__(self, cfg: CogVideoXConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
        self.pipe = None

    def load_models(self) -> None:
        if self.pipe is not None:
            return
        from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline

        self.pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            self.cfg.model_path, torch_dtype=self.dtype
        ).to(self.device)
        self.pipe.scheduler = CogVideoXDPMScheduler.from_config(
            self.pipe.scheduler.config, timestep_spacing="trailing"
        )
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()
        self.pipe.transformer.requires_grad_(False)
        self.pipe.transformer.eval()

    def transfer_motion(
        self,
        ref_frames_rgb: np.ndarray,
        source_prompt: str,
        target_prompt: str,
        pixel_masks: np.ndarray,
        target_image: Image.Image,
        subject_phrases: Optional[Sequence[str]] = None,
        override_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute training-free multi-object motion transfer on CogVideoX-5B-I2V.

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

        nframes, height, width = cfg.num_frames, cfg.height, cfg.width
        idxs = np.linspace(0, len(ref_frames_rgb) - 1, nframes).round().astype(int)
        ref_frames = np.stack(
            [cv2.resize(ref_frames_rgb[i], (width, height), interpolation=cv2.INTER_AREA) for i in idxs],
            axis=0,
        )
        masks_px = resize_and_sort_pixel_masks(pixel_masks, nframes, height, width, sort_left_to_right=True)
        K = masks_px.shape[0]

        pipe = self.pipe
        tr = pipe.transformer
        with torch.no_grad():
            src_embeds, _ = pipe.encode_prompt(
                source_prompt, "", do_classifier_free_guidance=False, device=self.device, dtype=self.dtype
            )
            tgt_embeds, neg_embeds = pipe.encode_prompt(
                target_prompt, cfg.negative_prompt, do_classifier_free_guidance=True, device=self.device, dtype=self.dtype
            )
        text_len = int(tgt_embeds.shape[1])

        ref_t = torch.from_numpy(ref_frames).float().permute(3, 0, 1, 2).unsqueeze(0).to(device=self.device, dtype=self.dtype) / 127.5 - 1.0
        tgt_pil = target_image.convert("RGB").resize((width, height), Image.BICUBIC)
        tgt_f0 = torch.from_numpy(np.array(tgt_pil)).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=self.device, dtype=self.dtype) / 127.5 - 1.0
        ref_f0 = ref_t[:, :, :1]

        with torch.no_grad():
            z_ref = (pipe.vae.encode(ref_t).latent_dist.mean * pipe.vae.config.scaling_factor).permute(0, 2, 1, 3, 4)
            z_ref_f0 = (pipe.vae.encode(ref_f0).latent_dist.mode() * pipe.vae.config.scaling_factor).permute(0, 2, 1, 3, 4)
            z_tgt_f0 = (pipe.vae.encode(tgt_f0).latent_dist.mode() * pipe.vae.config.scaling_factor).permute(0, 2, 1, 3, 4)

        _, F_lat, C_lat, H_lat, W_lat = z_ref.shape
        p = tr.config.patch_size
        h_p, w_p = H_lat // p, W_lat // p
        S = h_p * w_p
        N_vid = F_lat * S

        pad_zeros = torch.zeros((1, F_lat - 1, C_lat, H_lat, W_lat), device=self.device, dtype=self.dtype)
        ref_f0_cat = torch.cat([z_ref_f0, pad_zeros], dim=1)
        tgt_f0_cat = torch.cat([z_tgt_f0, pad_zeros], dim=1)
        pack_in = lambda x_noisy, f0_cat: torch.cat([x_noisy, f0_cat], dim=2)

        image_rotary_emb = pipe._prepare_rotary_positional_embeddings(height, width, F_lat, self.device)

        masks_lat_np, patch_masks_tight, patch_masks_dil = prepare_latent_and_patch_masks(
            masks_px, F_lat, H_lat, W_lat, h_p, w_p, self.device, threshold=cfg.mask_threshold
        )
        bw_flows_lat, cam_scale, bg_p85 = compute_dis_flows_and_camera_scale(
            ref_frames, masks_px, F_lat, H_lat, W_lat, flow_hw=(240, 360)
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

        mdma_parts = build_cogvideox_mdma_parts(
            pipe.tokenizer, target_prompt, text_len, patch_masks_dil, subject_phrases, self.device
        )

        procs: List[CogVideoXMotionProcessor] = []
        inj_all = sorted(set(cfg.inj_blocks))
        for b_idx, blk in enumerate(tr.transformer_blocks):
            proc = CogVideoXMotionProcessor(b_idx)
            proc.mdma_parts = mdma_parts
            if b_idx in cfg.inj_blocks:
                w_bg_k = cfg.k_fg * cfg.bg_k_ratio * cam_scale
                proc.set_maps(
                    None,
                    make_map(cfg.k_fg, w_bg_k, zero_f0=False),
                    make_map(cfg.v_fg, 0.0, zero_f0=cfg.f0_keep),
                )
            blk.attn1.set_processor(proc)
            procs.append(proc)

        def set_mdma(on: bool):
            for pr in procs:
                pr.mdma_active = on

        def set_inject(on: bool):
            for b in inj_all:
                procs[b].inject_qkv = on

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
            procs[b].capture_qk = True
            procs[b].detach_capture = True
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            _forward_partial_cogvideox(
                tr, pack_in(z_ref, ref_f0_cat), src_embeds, torch.tensor([0], device=self.device),
                image_rotary_emb, max_amf_b, use_ckpt=False
            )

        cross_frame = ~torch.eye(F_lat, dtype=torch.bool, device=self.device).unsqueeze(-1)
        ref_obj_amfs, ref_bg_amfs, obj_active_masks, bg_active_masks = {}, {}, {}, {}
        for b in amf_blocks:
            lg = compute_video_attention_logits(procs[b].cap_q, procs[b].cap_k, F_lat, S)
            obj_amfs_b, obj_act_b = [], []
            for k in range(K):
                ramf_k = amf_from_logits(
                    lg, coords, temp=cfg.amf_temp, argmax=True, key_mask=obj_key_masks[k]
                ).detach()
                obj_amfs_b.append(ramf_k)
                # Full decoupled region across all cross-frame pairs i != j (Eq. 1 & Eq. 7),
                # preserving zero-displacement anchors on static subjects.
                obj_act_b.append(decoupled_masks[k] & cross_frame)
            ramf_bg = amf_from_logits(
                lg, coords, temp=cfg.amf_temp, argmax=True, key_mask=bg_key_mask
            ).detach()
            ref_obj_amfs[b] = obj_amfs_b
            ref_bg_amfs[b] = ramf_bg
            obj_active_masks[b] = obj_act_b
            bg_active_masks[b] = bg_tight_flat.unsqueeze(1).expand(F_lat, F_lat, S) & (torch.norm(ramf_bg, dim=-1) > 0)
            procs[b].capture_qk = False
            procs[b].clear_capture()

        # Fresh DPM scheduler & warped/standard initial noise
        from diffusers import CogVideoXDPMScheduler
        scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        scheduler.set_timesteps(cfg.num_inference_steps, device=self.device)
        timesteps = scheduler.timesteps

        if cfg.warp_rho > 0:
            init_latents = build_warped_gaussian_noise(
                bw_flows_lat, masks_lat_np, F_lat, C_lat, H_lat, W_lat,
                rho=cfg.warp_rho, mask_warp=cfg.mask_warp, seed=cfg.seed,
                device=self.device, layout="bftchw",
            ).to(dtype=self.dtype) * scheduler.init_noise_sigma
        else:
            gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
            init_latents = torch.randn((1, F_lat, C_lat, H_lat, W_lat), generator=gen, device=self.device, dtype=self.dtype) * scheduler.init_noise_sigma

        latents = init_latents.clone()
        x0_prev = None
        lr_sched = np.linspace(cfg.lr_start, cfg.lr_end, max(cfg.amf_end_step + 1, 1))
        max_inj_b = max(inj_all) if inj_all else -1
        fg_lat_mask = torch.from_numpy(masks_lat_np.any(axis=0)).to(
            device=self.device, dtype=torch.float32
        ).view(1, F_lat, 1, H_lat, W_lat)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.dtype == torch.float16))
        loss_history: List[Dict[str, float]] = []

        for i, t in enumerate(timesteps):
            inj_on = len(inj_all) > 0 and i <= cfg.inj_end_step
            opt_on = len(amf_blocks) > 0 and i <= cfg.amf_end_step and cfg.opt_steps > 0
            mdma_on = i <= cfg.mdma_end_step

            if inj_on:
                set_mdma(False)
                set_inject(False)
                for b in inj_all:
                    procs[b].copy_qkv = True
                noisy_ref = scheduler.add_noise(z_ref, init_latents, t)
                noisy_ref_in = scheduler.scale_model_input(noisy_ref, t)
                with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                    _forward_partial_cogvideox(
                        tr, pack_in(noisy_ref_in, ref_f0_cat), src_embeds,
                        t.expand(1).to(self.device), image_rotary_emb, max_inj_b, use_ckpt=False
                    )
                for b in inj_all:
                    procs[b].copy_qkv = False

            if opt_on:
                lr = float(lr_sched[i])
                opt_x = latents.clone().detach().float().requires_grad_(True)
                optimizer = torch.optim.Adam([opt_x], lr=lr)
                set_mdma(mdma_on)
                set_inject(inj_on)
                for b in amf_blocks:
                    procs[b].capture_qk = True
                    procs[b].detach_capture = False

                last_amf = last_mta = 0.0
                for _ in range(cfg.opt_steps):
                    optimizer.zero_grad()
                    with torch.autocast("cuda", dtype=self.dtype):
                        x_scaled = scheduler.scale_model_input(opt_x, t)
                        _forward_partial_cogvideox(
                            tr, pack_in(x_scaled, tgt_f0_cat), tgt_embeds,
                            t.expand(1).to(self.device), image_rotary_emb, max_amf_b, use_ckpt=True
                        )
                    tot_amf = opt_x.new_tensor(0.0)
                    tot_mta = opt_x.new_tensor(0.0)
                    for b in amf_blocks:
                        lg = compute_video_attention_logits(procs[b].cap_q, procs[b].cap_k, F_lat, S)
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
                                mask_target_keys=False,
                            )
                        if cfg.w_mta > 0:
                            tot_mta = tot_mta + compute_mta_loss(
                                lg, m_tight_flat, m0_dil_flat, bg_tight_flat, bg0_mask_flat,
                                temp=cfg.amf_temp, bidirectional=cfg.bidir_mta,
                            )
                        procs[b].clear_capture()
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
                    procs[b].capture_qk = False
                    procs[b].clear_capture()
                latents = opt_x.detach().to(dtype=self.dtype)
                loss_history.append({"step": i, "t": float(t.item()), "amf": last_amf, "mta": last_mta})

            latent_in = scheduler.scale_model_input(latents, t)
            ts = t.expand(1).to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                set_mdma(mdma_on)
                set_inject(inj_on)
                noise_pred_text = tr(
                    hidden_states=pack_in(latent_in, tgt_f0_cat),
                    encoder_hidden_states=tgt_embeds,
                    timestep=ts,
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False,
                )[0].float()
                set_mdma(False)
                set_inject(False)
                noise_pred_uncond = tr(
                    hidden_states=pack_in(latent_in, tgt_f0_cat),
                    encoder_hidden_states=neg_embeds,
                    timestep=ts,
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False,
                )[0].float()

            noise_pred = noise_pred_uncond + cfg.guidance_scale * (noise_pred_text - noise_pred_uncond)
            latents, x0_prev = scheduler.step(
                noise_pred, x0_prev, t, timesteps[i - 1] if i > 0 else None, latents, return_dict=False
            )
            latents = latents.to(dtype=self.dtype)

        for pr in procs:
            pr.clear_saved()
            pr.clear_capture()

        with torch.no_grad():
            dec = pipe.decode_latents(latents)
        pil_frames = pipe.video_processor.postprocess_video(video=dec, output_type="pil")[0]
        frames_rgb = np.stack([np.asarray(fr) for fr in pil_frames], axis=0)

        info = {
            "backbone": "cogvideox-5b-i2v",
            "mode": "i2v",
            "num_frames": int(frames_rgb.shape[0]),
            "height": int(frames_rgb.shape[1]),
            "width": int(frames_rgb.shape[2]),
            "cam_scale": cam_scale,
            "bg_flow_p85": bg_p85,
            "max_occlusion_iou": float(occ_iou.max().item()),
            "mdma_enabled": mdma_parts is not None,
            "elapsed_sec": time.time() - t_start,
            "loss_history": loss_history,
        }
        return frames_rgb, info
