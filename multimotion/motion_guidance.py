"""
Shared training-free multi-object motion guidance utilities for MultiMotion.

Provides backbone-agnostic building blocks shared by Wan2.2-TI2V-5B and CogVideoX-5B-I2V:
  - Deterministic left-to-right object mask ordering
  - Prompt phrase token lookup for Mask-Decoupled Multi-Object Attention (MDMA)
  - High-resolution frame-by-frame DIS optical flow chaining and adaptive camera-motion scaling
  - Marginal-preserving warped Gaussian noise advection with SAM 2 mask fallback
  - Single-GEMM video self-attention logits, AMF displacement, balanced Mask-AMF loss,
    and Mask-Trajectory Cross-Frame Attention Loss (MTA-Loss)
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def resize_and_sort_pixel_masks(
    masks_raw: np.ndarray,
    num_frames: int,
    height: int,
    width: int,
    sort_left_to_right: bool = True,
) -> np.ndarray:
    """
    Resample and resize binary pixel masks (K, T_raw, H_raw, W_raw) to (K, num_frames, height, width).
    Optionally sorts objects left-to-right by their frame-0 horizontal centroid so object indices
    align consistently with prompt entity order.
    """
    masks_bool = np.asarray(masks_raw).astype(bool)
    if masks_bool.ndim == 3:
        masks_bool = masks_bool[None]
    K, T_raw = masks_bool.shape[:2]
    m_idxs = np.linspace(0, T_raw - 1, num_frames).round().astype(int)
    masks_nf = masks_bool[:, m_idxs]

    masks_px = np.zeros((K, num_frames, height, width), dtype=bool)
    for k in range(K):
        for f_i in range(num_frames):
            masks_px[k, f_i] = (
                cv2.resize(
                    masks_nf[k, f_i].astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )

    if sort_left_to_right and K > 1:
        order = sorted(
            range(K),
            key=lambda k: float(np.where(masks_px[k, 0])[1].mean())
            if masks_px[k, 0].any()
            else 1e9,
        )
        masks_px = masks_px[order]
    return masks_px


def prepare_latent_and_patch_masks(
    masks_px: np.ndarray,
    num_latent_frames: int,
    latent_h: int,
    latent_w: int,
    patch_h: int,
    patch_w: int,
    device: torch.device,
    threshold: float = 0.35,
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """
    Downsample pixel masks (K, T, H, W) into:
      - masks_lat_np: (K, F_lat, H_lat, W_lat) bool numpy array
      - patch_masks_tight: (K, F_lat, patch_h, patch_w) bool tensor on device
      - patch_masks_dilated: (K, F_lat, patch_h, patch_w) 3x3 dilated bool tensor on device
    """
    K = masks_px.shape[0]
    mt = torch.from_numpy(masks_px.astype(np.float32)).unsqueeze(1)  # (K, 1, T, H, W)
    masks_lat_np = (
        F.interpolate(mt, size=(num_latent_frames, latent_h, latent_w), mode="trilinear", align_corners=False)
        .squeeze(1)
        > threshold
    ).numpy()
    pm_raw = F.interpolate(mt, size=(num_latent_frames, patch_h, patch_w), mode="trilinear", align_corners=False).squeeze(1)
    patch_masks_tight = (pm_raw > threshold).to(device)
    patch_masks_dilated = (
        F.max_pool2d(
            patch_masks_tight.float().view(K * num_latent_frames, 1, patch_h, patch_w),
            kernel_size=3,
            stride=1,
            padding=1,
        ).view(K, num_latent_frames, patch_h, patch_w)
        > 0.5
    )
    return masks_lat_np, patch_masks_tight, patch_masks_dilated


def find_phrase_token_indices(tokenizer, prompt: str, phrase: str) -> List[int]:
    """Return token index positions where `phrase` appears as a contiguous subsequence in `prompt`."""
    toks = tokenizer.encode(prompt, add_special_tokens=False)
    ptoks = tokenizer.encode(phrase, add_special_tokens=False)
    if not ptoks:
        return []
    for i in range(len(toks) - len(ptoks) + 1):
        if toks[i : i + len(ptoks)] == ptoks:
            return list(range(i, i + len(ptoks)))
    return []


def compute_dis_flows_and_camera_scale(
    ref_frames_rgb: np.ndarray,
    masks_px: np.ndarray,
    num_latent_frames: int,
    latent_h: int,
    latent_w: int,
    flow_hw: Tuple[int, int] = (240, 360),
) -> Tuple[List[np.ndarray], float, float]:
    """
    Compute consecutive frame-by-frame backward DIS optical flows at `flow_hw`,
    compose them accurately across each VAE temporal stride, and estimate an automatic
    camera-motion scale in [0, 1] from background optical flow magnitude.

    Returns:
      - bw_flows_lat: list of (num_latent_frames - 1) arrays of shape (latent_h, latent_w, 2)
      - cam_scale: float in [0, 1] (near 0 for static camera, near 1 for strong camera pan)
      - bg_flow_p85: median 85th-percentile background flow magnitude (pixels/frame at `flow_hw`)
    """
    T = len(ref_frames_rgb)
    fh, fw = flow_hw
    grays = [
        cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        for f in ref_frames_rgb
    ]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    step_bw: List[Optional[np.ndarray]] = [None]
    bg_mags: List[float] = []
    fg_union_px = masks_px.any(axis=0)  # (T, H, W)
    for f in range(1, T):
        fl = dis.calc(grays[f], grays[f - 1], None)
        step_bw.append(fl)
        fg_s = cv2.resize(fg_union_px[f].astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
        bg_s = ~fg_s
        if bg_s.any():
            bg_mags.append(float(np.percentile(np.linalg.norm(fl, axis=-1)[bg_s], 85)))
    bg_flow_p85 = float(np.median(bg_mags)) if bg_mags else 0.0
    cam_scale = float(np.clip((bg_flow_p85 - 0.5) / 2.0, 0.0, 1.0))

    t_idxs = np.linspace(0, T - 1, num_latent_frames).round().astype(int)
    ys_f, xs_f = np.meshgrid(np.arange(fh, dtype=np.float32), np.arange(fw, dtype=np.float32), indexing="ij")
    bw_flows_lat: List[np.ndarray] = []
    for t in range(1, num_latent_frames):
        f_end, f_start = int(t_idxs[t]), int(t_idxs[t - 1])
        cur_x, cur_y = xs_f.copy(), ys_f.copy()
        for f in range(f_end, f_start, -1):
            fl = step_bw[f]
            dx = cv2.remap(fl[..., 0], cur_x, cur_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dy = cv2.remap(fl[..., 1], cur_x, cur_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cur_x = np.clip(cur_x + dx, 0, fw - 1)
            cur_y = np.clip(cur_y + dy, 0, fh - 1)
        tot_dx = (cur_x - xs_f) * (latent_w / float(fw))
        tot_dy = (cur_y - ys_f) * (latent_h / float(fh))
        dx_l = cv2.resize(tot_dx, (latent_w, latent_h), interpolation=cv2.INTER_LINEAR)
        dy_l = cv2.resize(tot_dy, (latent_w, latent_h), interpolation=cv2.INTER_LINEAR)
        bw_flows_lat.append(np.stack([dx_l, dy_l], axis=-1))

    return bw_flows_lat, cam_scale, bg_flow_p85


def build_warped_gaussian_noise(
    bw_flows_lat: Sequence[np.ndarray],
    masks_lat_np: np.ndarray,
    num_frames: int,
    num_channels: int,
    height: int,
    width: int,
    rho: float,
    mask_warp: bool,
    seed: int,
    device: torch.device,
    layout: str = "bftchw",
) -> torch.Tensor:
    """
    Marginal-preserving Gaussian noise advection along chained DIS optical flow,
    with optional SAM 2 mask-guided normalized-bbox fallback for large articulated motions.
    Every voxel preserves exact N(0, 1) marginal distribution via collision deduplication.

    Args:
      layout: 'bftchw' -> (1, F, C, H, W) (CogVideoX), 'bcfhw' -> (1, C, F, H, W) (Wan).
    """
    rng = np.random.RandomState(seed)
    noise = np.zeros((1, num_frames, num_channels, height, width), dtype=np.float32)
    noise[0, 0] = rng.randn(num_channels, height, width).astype(np.float32)

    s_rho = math.sqrt(max(min(rho, 0.99), 0.0))
    s_rem = math.sqrt(max(1.0 - rho, 0.0))
    ys_grid, xs_grid = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    K = masks_lat_np.shape[0]

    for t in range(1, num_frames):
        fl = bw_flows_lat[t - 1]
        src_x = np.rint(xs_grid + fl[..., 0]).astype(np.int32)
        src_y = np.rint(ys_grid + fl[..., 1]).astype(np.int32)

        if mask_warp:
            for k in range(K):
                m_cur = masks_lat_np[k, t]
                m_prv = masks_lat_np[k, t - 1]
                if not m_cur.any() or not m_prv.any():
                    continue
                ys_c, xs_c = np.where(m_cur)
                ys_p, xs_p = np.where(m_prv)
                y0c, y1c = ys_c.min(), max(ys_c.max(), ys_c.min() + 1)
                x0c, x1c = xs_c.min(), max(xs_c.max(), xs_c.min() + 1)
                y0p, y1p = ys_p.min(), max(ys_p.max(), ys_p.min() + 1)
                x0p, x1p = xs_p.min(), max(xs_p.max(), xs_p.min() + 1)
                for y, x in zip(ys_c, xs_c):
                    sy, sx = src_y[y, x], src_x[y, x]
                    if not (0 <= sy < height and 0 <= sx < width and m_prv[sy, sx]):
                        u = (x - x0c) / float(x1c - x0c)
                        v = (y - y0c) / float(y1c - y0c)
                        src_x[y, x] = int(np.clip(round(x0p + u * (x1p - x0p)), 0, width - 1))
                        src_y[y, x] = int(np.clip(round(y0p + v * (y1p - y0p)), 0, height - 1))

        valid = (src_x >= 0) & (src_x < width) & (src_y >= 0) & (src_y < height)
        fresh = rng.randn(num_channels, height, width).astype(np.float32)
        out_t = fresh.copy()
        seen = np.zeros((height, width), dtype=bool)
        for y in range(height):
            for x in range(width):
                if valid[y, x]:
                    sy, sx = src_y[y, x], src_x[y, x]
                    if not seen[sy, sx]:
                        seen[sy, sx] = True
                        out_t[:, y, x] = s_rho * noise[0, t - 1, :, sy, sx] + s_rem * fresh[:, y, x]
        noise[0, t] = out_t

    out = torch.from_numpy(noise).to(device=device)
    if layout == "bcfhw":
        out = out.permute(0, 2, 1, 3, 4).contiguous()
    elif layout != "bftchw":
        raise ValueError(f"Unsupported layout '{layout}'. Expected 'bftchw' or 'bcfhw'.")
    return out


def compute_video_attention_logits(
    q_vid: torch.Tensor,
    k_vid: torch.Tensor,
    num_latent_frames: int,
    spatial_tokens: int,
) -> torch.Tensor:
    """
    Head-averaged cross-frame video self-attention logits via a single flattened GEMM.

    Args:
      q_vid, k_vid: (1, H, F*S, D)
    Returns:
      logits: (F, F, S, S) where logits[i, j, m, n] is query (frame i, patch m) -> key (frame j, patch n).
    """
    _, H, N, d = q_vid.shape
    scale = 1.0 / (H * math.sqrt(d))
    qf = q_vid[0].permute(1, 0, 2).reshape(N, H * d).float()
    kf = k_vid[0].permute(1, 0, 2).reshape(N, H * d).float()
    logits = torch.matmul(qf, kf.T) * scale
    return logits.view(num_latent_frames, spatial_tokens, num_latent_frames, spatial_tokens).permute(0, 2, 1, 3)


def make_patch_coords(patch_h: int, patch_w: int, device: torch.device) -> torch.Tensor:
    """Create (S, 2) spatial patch coordinates (x, y) on `device`."""
    ys, xs = torch.meshgrid(
        torch.arange(patch_h, device=device, dtype=torch.float32),
        torch.arange(patch_w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs.flatten(), ys.flatten()], dim=-1)


def build_cross_frame_key_masks(
    m_tight_flat: torch.Tensor,
    m_dil_flat: torch.Tensor,
    bg_tight_flat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build Key-side cross-frame mask constraints M_cross^{i,j} (Eq. 3) for each object and background:
      - Object s_k keys in frame j: dilated region M_dil(k, j) strictly excluding all other
        objects' tight regions M_tight(m != k, j), preventing inter-object key interference
        (falls back to M_tight(k, j), and to all-valid if object k is absent in frame j).
      - Background keys in frame j: bg_tight_flat(j) (strictly excluding foreground objects;
        falls back to all-valid if a frame has no background patches).

    Args:
      m_tight_flat: (K, F, S) bool
      m_dil_flat:   (K, F, S) bool
      bg_tight_flat: (F, S) bool
    Returns:
      (obj_key_masks: (K, F, S) bool, bg_key_mask: (F, S) bool)
    """
    K, F_p, S = m_tight_flat.shape
    device = m_tight_flat.device
    obj_key_masks = torch.zeros((K, F_p, S), dtype=torch.bool, device=device)

    for k in range(K):
        if K > 1:
            other_tight = torch.zeros((F_p, S), dtype=torch.bool, device=device)
            for m in range(K):
                if m != k:
                    other_tight |= m_tight_flat[m]
            km = m_dil_flat[k] & (~other_tight)
        else:
            km = m_dil_flat[k].clone()

        empty = ~km.any(dim=-1)
        if empty.any():
            km[empty] = m_tight_flat[k][empty]
            still_empty = ~km.any(dim=-1)
            if still_empty.any():
                km[still_empty] = True
        obj_key_masks[k] = km

    bg_key_mask = bg_tight_flat.clone()
    bg_empty = ~bg_key_mask.any(dim=-1)
    if bg_empty.any():
        bg_key_mask[bg_empty] = True
    return obj_key_masks, bg_key_mask


def amf_from_logits(
    logits: torch.Tensor,
    coords: torch.Tensor,
    temp: float = 2.0,
    argmax: bool = False,
    key_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute Attention Motion Flow (F, F, S, 2) from cross-frame logits (F, F, S, S).

    When `key_mask` of shape `(F, S)` or `(F, F, S)` (bool) is supplied, applies the
    Key-side cross-frame mask constraint M_cross^{i,j} (Eq. 3) before argmax / softmax
    so attention is restricted strictly to valid region keys.
    """
    S = coords.shape[0]
    if key_mask is not None:
        km = key_mask.bool()
        if km.ndim == 2:
            empty = ~km.any(dim=-1)
            if empty.any():
                km = km.clone()
                km[empty] = True
            km_exp = km.unsqueeze(0).unsqueeze(2)  # (1, F, 1, S)
        else:
            empty = ~km.any(dim=-1)
            if empty.any():
                km = km.clone()
                km[empty] = True
            km_exp = km.unsqueeze(2)  # (F, F, 1, S)
        masked_logits = logits.masked_fill(~km_exp, -1e9)
    else:
        masked_logits = logits

    if argmax:
        return coords[masked_logits.argmax(dim=-1)] - coords.view(1, 1, S, 2)
    probs = F.softmax(masked_logits * temp, dim=-1)
    return torch.einsum("ijmn,nd->ijmd", probs, coords) - coords.view(1, 1, S, 2)


def compute_mask_aware_amf_loss(
    logits: torch.Tensor,
    coords: torch.Tensor,
    ref_obj_amfs: Sequence[torch.Tensor],
    ref_bg_amf: torch.Tensor,
    obj_active_masks: Sequence[torch.Tensor],
    bg_active_mask: torch.Tensor,
    obj_key_masks: Optional[torch.Tensor] = None,
    bg_key_mask: Optional[torch.Tensor] = None,
    temp: float = 2.0,
    cam_scale: float = 0.0,
    occlusion_weights: Optional[torch.Tensor] = None,
    mask_target_keys: bool = True,
) -> torch.Tensor:
    """
    Mask-aware Attention Motion Flow Loss (Eq. 1, 3, 6-10):
      - Evaluates on decoupled active query regions M_{s_k}^{i|j} (Eq. 1) for exact
        mathematical equivalence to full attention at a fraction of memory/compute.
      - When `mask_target_keys=True` and key masks are provided, also restricts target
        soft-AMF keys with M_cross^{i,j} (Eq. 3) before softmax; when `False`, uses
        full-frame target softmax against the Eq. 3 key-masked reference AMF.
      - Normalizes per-object area and applies adaptive occlusion decay exp(-alpha * IoU) (Eq. 10).
    """
    obj_losses = []
    for k, mk in enumerate(obj_active_masks):
        if not mk.any():
            continue
        fi, fj, qi = torch.where(mk)
        sub_lg = logits[fi, fj, qi]
        if mask_target_keys and obj_key_masks is not None:
            sub_lg = sub_lg.masked_fill(~obj_key_masks[k][fj], -1e9)
        probs = F.softmax(sub_lg * temp, dim=-1)
        gen_disp = torch.matmul(probs, coords) - coords[qi]
        ref_disp = ref_obj_amfs[k][fi, fj, qi]
        diff_sq = (gen_disp - ref_disp).pow(2).mean(dim=-1)
        if occlusion_weights is not None:
            w_sub = occlusion_weights[k, fi, fj]
            obj_losses.append((diff_sq * w_sub).sum() / w_sub.sum().clamp_min(1e-6))
        else:
            obj_losses.append(diff_sq.mean())

    loss = sum(obj_losses) / max(len(obj_losses), 1) if obj_losses else logits.new_tensor(0.0)
    if bg_active_mask.any():
        fi, fj, qi = torch.where(bg_active_mask)
        sub_lg = logits[fi, fj, qi]
        if mask_target_keys and bg_key_mask is not None:
            sub_lg = sub_lg.masked_fill(~bg_key_mask[fj], -1e9)
        probs = F.softmax(sub_lg * temp, dim=-1)
        gen_disp = torch.matmul(probs, coords) - coords[qi]
        ref_disp = ref_bg_amf[fi, fj, qi]
        bg_weight = 0.25 * cam_scale + 0.10
        loss = loss + bg_weight * (gen_disp - ref_disp).pow(2).mean()
    return loss


def compute_mta_loss(
    logits: torch.Tensor,
    m_tight: torch.Tensor,
    m0_dilated: torch.Tensor,
    bg_tight: torch.Tensor,
    bg0_mask: torch.Tensor,
    temp: float = 2.0,
    bidirectional: bool = False,
) -> torch.Tensor:
    """
    Mask-Trajectory Cross-Frame Attention Loss (MTA-Loss):
      - Pulls frame f>0 tokens inside M_k(f) to attend to frame-0 object region M_k(0)
        so large articulated poses (e.g. standing upright, paw reach) source features from the target object.
      - Pulls background tokens M_bg(f) toward frame-0 background M_bg(0) to prevent ghosting.
      - Optional `bidirectional=True` adds adjacent-frame (f -> f-1) object continuity.
    """
    K, F_p, S = m_tight.shape
    probs_0 = F.softmax(logits[1:, 0, :, :] * temp, dim=-1)  # (F_p-1, S, S)
    obj_losses = []
    for k in range(K):
        tgt = m_tight[k, 1:]
        if tgt.any():
            mass = (probs_0 * m0_dilated[k].view(1, 1, S)).sum(dim=-1)
            obj_losses.append((-torch.log(mass[tgt].clamp_min(1e-5))).mean())
    loss = sum(obj_losses) / max(len(obj_losses), 1) if obj_losses else logits.new_tensor(0.0)

    bg_f = bg_tight[1:]
    if bg_f.any() and float(bg0_mask.sum().item()) > 0:
        mass_bg = (probs_0 * bg0_mask.view(1, 1, S)).sum(dim=-1)
        loss = loss + 0.5 * (-torch.log(mass_bg[bg_f].clamp_min(1e-5))).mean()

    if bidirectional:
        step_losses = []
        for f in range(1, F_p):
            p_prev = F.softmax(logits[f, f - 1] * temp, dim=-1)
            for k in range(K):
                tgt_f = m_tight[k, f]
                src_p = m_tight[k, f - 1].float()
                if tgt_f.any() and float(src_p.sum().item()) > 0:
                    mass_s = (p_prev * src_p.view(1, S)).sum(dim=-1)
                    step_losses.append((-torch.log(mass_s[tgt_f].clamp_min(1e-5))).mean())
        if step_losses:
            loss = loss + 0.5 * (sum(step_losses) / len(step_losses))
    return loss
