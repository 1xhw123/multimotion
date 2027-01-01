r"""
Multi-Object Motion Decomposition (arXiv:2512.07500, Sec. 3.1).

Implements:
- Instance-level video segmentation via SAM 2 (explicit point/box prompts or automatic
  multi-object discovery + SAM 2 video propagation, plus loading pre-saved masks).
- Alignment of pixel masks (K, F, H, W) to causal 3D-VAE + DiT patch space (K, F_p, H_p, W_p).
- Motion Region Decoupling (Eq. 1):
      M_{s_k}^{i|j} = M_{s_k}^i \ union_{m != k} (M_{s_k}^i intersect M_{s_m}^j)
- Pairwise cross-frame occlusion IoU for Adaptive Weight Adjustment (Eq. 10):
      IoU(M_{s_k}^i, union_{m != k} M_{s_m}^j)
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class DecomposedMasks:
    """Container holding pixel-space and DiT patch-space masks + decoupled regions."""
    pixel_masks: np.ndarray            # (K, F, H, W) bool
    patch_masks: torch.Tensor          # (K, F_p, S) bool, where S = H_p * W_p
    bg_patch_mask: torch.Tensor        # (F_p, S) bool
    decoupled_masks: torch.Tensor      # (K, F_p, F_p, S) bool: M_{s_k}^{i|j} (Eq. 1)
    occlusion_iou: torch.Tensor        # (K, F_p, F_p) float32: IoU(M_{s_k}^i, U_{m!=k} M_{s_m}^j) (Eq. 10)
    num_objects: int
    num_latent_frames: int
    patches_h: int
    patches_w: int


def downsample_masks_to_patch_space(
    pixel_masks: np.ndarray,
    num_latent_frames: int,
    patches_h: int,
    patches_w: int,
    temporal_stride: int = 4,
    threshold: float = 0.15,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Align binary pixel masks (K, F, H, W) to causal 3D-VAE DiT patch space (K, F_p, S) and
    background mask (F_p, S).

    Causal 3D VAEs map:
      - latent frame 0   <-> pixel frame 0
      - latent frame t>0 <-> pixel frames [temporal_stride*(t-1)+1 : temporal_stride*t+1]
    """
    assert pixel_masks.ndim == 4, f"Expected (K, F, H, W), got {pixel_masks.shape}"
    K, F_pix, H, W = pixel_masks.shape
    S = patches_h * patches_w

    if K == 0:
        empty_obj = torch.zeros((0, num_latent_frames, S), dtype=torch.bool, device=device)
        full_bg = torch.ones((num_latent_frames, S), dtype=torch.bool, device=device)
        return empty_obj, full_bg

    masks_t = torch.from_numpy(pixel_masks.astype(np.float32))  # (K, F_pix, H, W)
    if device is not None:
        masks_t = masks_t.to(device)

    # 1. Temporal aggregation aligned with causal 3D VAE
    lat_frames = []
    for t in range(num_latent_frames):
        if t == 0:
            chunk = masks_t[:, 0:1]
        else:
            start = temporal_stride * (t - 1) + 1
            end = min(temporal_stride * t + 1, F_pix)
            if start >= F_pix:
                chunk = masks_t[:, -1:]
            else:
                chunk = masks_t[:, start:end]
        # Mean across the 4 pixel frames represented by latent frame t
        lat_frames.append(chunk.mean(dim=1))  # (K, H, W)
    masks_lat = torch.stack(lat_frames, dim=1)  # (K, F_p, H, W)

    # 2. Spatial downsampling to patch grid (H_p, W_p) via area interpolation
    flat = masks_lat.reshape(K * num_latent_frames, 1, H, W)
    pooled = F.interpolate(flat, size=(patches_h, patches_w), mode="area")
    pooled = pooled.reshape(K, num_latent_frames, S)

    patch_masks = pooled > threshold

    # Ensure non-empty pixel masks never silently vanish at patch resolution
    for k in range(K):
        for t in range(num_latent_frames):
            if masks_lat[k, t].max() > 0.5 and not patch_masks[k, t].any():
                best_idx = pooled[k, t].argmax()
                patch_masks[k, t, best_idx] = True

    any_obj = patch_masks.any(dim=0)  # (F_p, S)
    bg_mask = ~any_obj
    return patch_masks, bg_mask


def compute_decoupled_motion_regions(
    patch_masks: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Motion Region Decoupling (Eq. 1) and cross-frame occlusion IoU (Eq. 10).

    Args:
        patch_masks: (K, F_p, S) boolean tensor.

    Returns:
        decoupled_masks: (K, F_p, F_p, S) bool, where
            decoupled_masks[k, i, j] = M_{s_k}^i \\ U_{m != k} (M_{s_k}^i & M_{s_m}^j)
        occlusion_iou: (K, F_p, F_p) float32, where
            occlusion_iou[k, i, j] = IoU(M_{s_k}^i, U_{m != k} M_{s_m}^j)
    """
    K, F_p, S = patch_masks.shape
    device = patch_masks.device

    if K == 0:
        return (
            torch.zeros((0, F_p, F_p, S), dtype=torch.bool, device=device),
            torch.zeros((0, F_p, F_p), dtype=torch.float32, device=device),
        )

    if K == 1:
        # Only one foreground object -> no inter-object overlap
        decoupled = patch_masks[:, :, None, :].expand(1, F_p, F_p, S).clone()
        iou = torch.zeros((1, F_p, F_p), dtype=torch.float32, device=device)
        return decoupled, iou

    decoupled_list = []
    iou_list = []
    for k in range(K):
        # M_{s_k}^i : (F_p, 1, S)
        mk_i = patch_masks[k].unsqueeze(1)
        # Union_{m != k} M_{s_m}^j : (1, F_p, S)
        other_idx = [m for m in range(K) if m != k]
        other_j = patch_masks[other_idx].any(dim=0).unsqueeze(0)  # (1, F_p, S)

        # Eq. (1): M_{s_k}^{i|j} = M_{s_k}^i \ (M_{s_k}^i intersect other_j)
        overlap = mk_i & other_j
        decoupled_k = mk_i & (~overlap)  # (F_p, F_p, S)
        decoupled_list.append(decoupled_k)

        # Eq. (10): IoU(M_{s_k}^i, other_j)
        inter = overlap.float().sum(dim=-1)          # (F_p, F_p)
        union = (mk_i | other_j).float().sum(dim=-1)  # (F_p, F_p)
        iou_k = torch.where(union > 0, inter / (union + eps), torch.zeros_like(inter))
        iou_list.append(iou_k)

    decoupled_masks = torch.stack(decoupled_list, dim=0)  # (K, F_p, F_p, S)
    occlusion_iou = torch.stack(iou_list, dim=0)          # (K, F_p, F_p)
    return decoupled_masks, occlusion_iou


def decompose_pixel_masks(
    pixel_masks: np.ndarray,
    num_latent_frames: int,
    patches_h: int,
    patches_w: int,
    temporal_stride: int = 4,
    threshold: float = 0.15,
    device: Optional[torch.device] = None,
) -> DecomposedMasks:
    """Full Sec. 3.1 decomposition from pixel masks -> patch masks, Eq. (1), and Eq. (10) IoUs."""
    patch_masks, bg_mask = downsample_masks_to_patch_space(
        pixel_masks=pixel_masks,
        num_latent_frames=num_latent_frames,
        patches_h=patches_h,
        patches_w=patches_w,
        temporal_stride=temporal_stride,
        threshold=threshold,
        device=device,
    )
    decoupled, iou = compute_decoupled_motion_regions(patch_masks)
    return DecomposedMasks(
        pixel_masks=pixel_masks.astype(bool),
        patch_masks=patch_masks,
        bg_patch_mask=bg_mask,
        decoupled_masks=decoupled,
        occlusion_iou=iou,
        num_objects=int(pixel_masks.shape[0]),
        num_latent_frames=num_latent_frames,
        patches_h=patches_h,
        patches_w=patches_w,
    )


class SAM2MaskExtractor:
    """
    SAM 2 multi-object video mask extractor (Sec. 3.1).

    Supports:
    1. Prompted video propagation: user specifies box or point clicks per object on frame 0
       (or any anchor frame), and SAM2VideoPredictor tracks every instance across all F frames.
    2. Automatic multi-object discovery: uses optical flow + SAM2AutomaticMaskGenerator on frame 0
       to select the top-K salient moving foreground objects, then tracks them with SAM2VideoPredictor.
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str = "cuda",
    ):
        self.checkpoint_path = checkpoint_path
        self.model_cfg = model_cfg
        self.device = device
        self._video_predictor = None
        self._image_model = None

    def _load_video_predictor(self):
        if self._video_predictor is None:
            from sam2.build_sam import build_sam2_video_predictor

            self._video_predictor = build_sam2_video_predictor(
                self.model_cfg,
                self.checkpoint_path,
                device=self.device,
            )
        return self._video_predictor

    def _load_auto_mask_generator(self):
        if self._image_model is None:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            sam2_model = build_sam2(
                self.model_cfg,
                self.checkpoint_path,
                device=self.device,
                apply_postprocessing=False,
            )
            self._image_model = SAM2AutomaticMaskGenerator(
                model=sam2_model,
                points_per_side=24,
                pred_iou_thresh=0.78,
                stability_score_thresh=0.85,
                min_mask_region_area=400,
            )
        return self._image_model

    @staticmethod
    def _discover_moving_object_prompts(
        frames_rgb: np.ndarray,
        auto_generator,
        max_objects: int = 2,
        min_area_frac: float = 0.015,
        max_area_frac: float = 0.35,
    ) -> List[Dict]:
        """
        Automatically discover top-K distinct moving objects on frame 0 using
        SAM 2 automatic mask proposals ranked by dense optical flow magnitude.
        """
        F_pix, H, W, _ = frames_rgb.shape
        total_area = float(H * W)

        # Compute aggregate motion magnitude across early frames (0 -> 4 -> 8 -> 12)
        flow_mag = np.zeros((H, W), dtype=np.float32)
        sample_indices = [i for i in [0, 4, 8, 12, 16] if i < F_pix]
        for a, b in zip(sample_indices[:-1], sample_indices[1:]):
            g1 = cv2.cvtColor(frames_rgb[a], cv2.COLOR_RGB2GRAY)
            g2 = cv2.cvtColor(frames_rgb[b], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            # Subtract median (camera motion) to highlight moving foreground objects
            mag = np.maximum(0.0, mag - np.median(mag))
            flow_mag += mag
        flow_mag /= max(1, len(sample_indices) - 1)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            anns = auto_generator.generate(frames_rgb[0])

        # Filter by reasonable foreground area and rank by motion * quality
        candidates = []
        for ann in anns:
            seg = ann["segmentation"].astype(bool)
            area_frac = seg.sum() / total_area
            if not (min_area_frac <= area_frac <= max_area_frac):
                continue
            ys, xs = np.where(seg)
            if len(xs) == 0:
                continue
            # Downweight huge background strips touching all 4 borders
            touches_borders = int(ys.min() == 0) + int(ys.max() == H - 1) + int(xs.min() == 0) + int(xs.max() == W - 1)
            if touches_borders >= 3:
                continue
            mean_motion = float(flow_mag[seg].mean())
            score = (mean_motion + 0.2) * float(ann.get("predicted_iou", 0.8)) * math.sqrt(area_frac)
            candidates.append((score, seg, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))

        candidates.sort(key=lambda x: x[0], reverse=True)

        selected_segs: List[np.ndarray] = []
        prompts: List[Dict] = []
        for score, seg, bbox in candidates:
            # Non-maximum suppression: skip masks overlapping heavily with already picked objects
            overlap = any(
                (seg & prev).sum() / max(1, min(seg.sum(), prev.sum())) > 0.25
                for prev in selected_segs
            )
            if overlap:
                continue
            selected_segs.append(seg)
            prompts.append({
                "obj_id": len(prompts) + 1,
                "frame_idx": 0,
                "box": bbox,
            })
            if len(prompts) >= max_objects:
                break

        return prompts

    def extract_masks(
        self,
        frames_rgb: np.ndarray,
        object_prompts: Optional[List[Dict]] = None,
        max_objects: int = 2,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Run SAM 2 video segmentation on frames_rgb (F, H, W, 3) uint8.

        Args:
            frames_rgb: Video frames uint8 RGB (F, H, W, 3).
            object_prompts: Optional list of dicts, each with:
                - "obj_id": int (1-based)
                - "frame_idx": int (default 0)
                - "box": [x1, y1, x2, y2] (optional)
                - "points": [[x, y], ...], "labels": [1/0, ...] (optional)
            max_objects: Used when object_prompts is None (auto discovery).

        Returns:
            masks: (K, F, H, W) bool numpy array.
            used_prompts: list of prompts used.
        """
        F_pix, H, W, _ = frames_rgb.shape

        if object_prompts is None or len(object_prompts) == 0:
            auto_gen = self._load_auto_mask_generator()
            object_prompts = self._discover_moving_object_prompts(
                frames_rgb, auto_gen, max_objects=max_objects
            )
            if len(object_prompts) == 0:
                raise RuntimeError("SAM 2 automatic object discovery found 0 objects. Please provide explicit prompts.")

        predictor = self._load_video_predictor()

        # SAM2VideoPredictor expects a directory of JPEG frames
        with tempfile.TemporaryDirectory(prefix="sam2_frames_") as tmp_dir:
            for idx in range(F_pix):
                Image.fromarray(frames_rgb[idx]).save(os.path.join(tmp_dir, f"{idx:05d}.jpg"), quality=95)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = predictor.init_state(video_path=tmp_dir)
                predictor.reset_state(state)

                obj_ids = []
                for p_idx, prompt in enumerate(object_prompts):
                    obj_id = int(prompt.get("obj_id", p_idx + 1))
                    frame_idx = int(prompt.get("frame_idx", 0))
                    box = np.array(prompt["box"], dtype=np.float32) if "box" in prompt and prompt["box"] is not None else None
                    points = np.array(prompt["points"], dtype=np.float32) if "points" in prompt and prompt["points"] is not None else None
                    labels = np.array(prompt["labels"], dtype=np.int32) if "labels" in prompt and prompt["labels"] is not None else None
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=frame_idx,
                        obj_id=obj_id,
                        points=points,
                        labels=labels,
                        box=box,
                    )
                    obj_ids.append(obj_id)

                id_to_idx = {oid: i for i, oid in enumerate(obj_ids)}
                masks = np.zeros((len(obj_ids), F_pix, H, W), dtype=bool)
                for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
                    for i, oid in enumerate(out_obj_ids):
                        if int(oid) in id_to_idx:
                            m = (out_mask_logits[i] > 0.0).squeeze(0).cpu().numpy()
                            masks[id_to_idx[int(oid)], out_frame_idx] = m

        return masks, object_prompts

    def offload(self):
        """Release GPU memory held by SAM 2 after mask extraction."""
        self._video_predictor = None
        self._image_model = None
        torch.cuda.empty_cache()


def save_masks_npz(masks: np.ndarray, path: str, prompts: Optional[List[Dict]] = None) -> None:
    """Save (K, F, H, W) boolean masks to disk."""
    import json

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(prompts or [])
    np.savez_compressed(path, masks=masks.astype(np.uint8), prompts=np.array(meta))


def load_masks_npz(path: str) -> np.ndarray:
    """Load (K, F, H, W) boolean masks from .npz or .npy file."""
    if path.endswith(".npy"):
        return np.load(path).astype(bool)
    data = np.load(path, allow_pickle=True)
    return data["masks"].astype(bool)
