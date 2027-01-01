"""
Quantitative Evaluation Metrics for MultiMotion (arXiv:2512.07500, Table 1 & Table 2).

Follows the standard video motion transfer evaluation protocol (SMM / DiTFlow):
1. Text Similarity (Text Sim. ↑):
   CLIP ViT-B/32 cosine similarity between generated video frames and target text prompt.
2. Temporal Consistency (Temp. Cons. ↑):
   CLIP ViT-B/32 cosine similarity between consecutive frames (t, t+1).
3. Motion Fidelity (Motion Fid. ↑):
   CoTracker3 offline point tracking (`cotracker3_offline`, grid_size=32) computing
   bidirectional Chamfer-style per-frame unit-vector displacement correlation following
   Yatim et al. (CVPR 2024):
     u[n, t] = d[n, t] / ||d[n, t]||_2
     S[n, m] = mean_t <u_gen[n, t], u_ref[m, t]>
     motion_fid = 0.5 * (mean_n max_m S[n, m] + mean_m max_n S[n, m])
   Falls back cleanly to Farneback dense tracklets only if CoTracker3 is unavailable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from multimotion.video_utils import load_video_frames


class VideoEvaluator:
    def __init__(
        self,
        clip_model_path: str = "checkpoints/clip-vit-base-patch32",
        use_cotracker: bool = True,
        cotracker_grid_size: int = 32,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.clip_model = CLIPModel.from_pretrained(clip_model_path).to(self.device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_path)
        self.cotracker_grid_size = cotracker_grid_size
        self.cotracker = None

        if use_cotracker:
            try:
                from cotracker.predictor import CoTrackerPredictor

                # Try loading cached checkpoint or torch.hub
                ckpt_dir = Path("checkpoints/cotracker")
                ckpt_path = ckpt_dir / "scaled_offline.pth"
                if ckpt_path.exists():
                    self.cotracker = CoTrackerPredictor(checkpoint=str(ckpt_path), v2=False, offline=True).to(self.device).eval()
                else:
                    self.cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(self.device).eval()
                print("[Evaluator] Loaded CoTracker3 offline for exact Motion Fidelity evaluation.", flush=True)
            except Exception as e:
                print(f"[Evaluator] CoTracker3 load failed ({e}); falling back to Farneback dense tracklets.", flush=True)
                self.cotracker = None

    @torch.no_grad()
    def compute_clip_metrics(
        self, frames_rgb: np.ndarray, prompt: str
    ) -> Tuple[float, float]:
        """Compute (text_similarity, temporal_consistency) via CLIP ViT-B/32."""
        pil_frames = [Image.fromarray(f) for f in frames_rgb]
        img_inputs = self.clip_processor(images=pil_frames, return_tensors="pt").to(self.device)
        txt_inputs = self.clip_processor(text=[prompt], return_tensors="pt", padding=True, truncation=True).to(self.device)

        img_feats = self.clip_model.get_image_features(**img_inputs)
        txt_feats = self.clip_model.get_text_features(**txt_inputs)

        img_feats = F.normalize(img_feats.float(), dim=-1)  # (F, D)
        txt_feats = F.normalize(txt_feats.float(), dim=-1)  # (1, D)

        text_sim = (img_feats @ txt_feats.T).squeeze(-1).mean().item()
        if img_feats.shape[0] > 1:
            temp_cons = (img_feats[:-1] * img_feats[1:]).sum(dim=-1).mean().item()
        else:
            temp_cons = 1.0

        return float(text_sim), float(temp_cons)

    @torch.no_grad()
    def _extract_cotracker_tracklets(
        self, frames_rgb: np.ndarray, mask_f0: Optional[np.ndarray] = None
    ) -> torch.Tensor:
        """Run CoTracker3 offline on (F, H, W, 3) uint8 RGB frames -> tracklets (N, F, 2)."""
        # Resize to 512x320 for fast, consistent CoTracker3 tracking
        resized = np.stack([cv2.resize(f, (512, 320), interpolation=cv2.INTER_AREA) for f in frames_rgb], axis=0)
        video = torch.from_numpy(resized).permute(0, 3, 1, 2).unsqueeze(0).float().to(self.device)  # (1, T, 3, H, W)
        segm_mask = None
        if mask_f0 is not None:
            m_res = cv2.resize(mask_f0.astype(np.uint8), (512, 320), interpolation=cv2.INTER_NEAREST)
            if m_res.sum() >= 16:
                segm_mask = torch.from_numpy(m_res).unsqueeze(0).unsqueeze(0).float().to(self.device)

        pred_tracks, _ = self.cotracker(video, grid_size=self.cotracker_grid_size, segm_mask=segm_mask)
        # pred_tracks: (1, T, N, 2) -> (N, T, 2)
        return pred_tracks[0].permute(1, 0, 2).contiguous()

    @staticmethod
    def _extract_farneback_tracklets(
        frames_rgb: np.ndarray,
        grid_h: int = 20,
        grid_w: int = 30,
        mask_f0: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        F_len, H, W, _ = frames_rgb.shape
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
        ys = np.linspace(H * 0.05, H * 0.95, grid_h)
        xs = np.linspace(W * 0.05, W * 0.95, grid_w)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.flatten(), gy.flatten()], axis=-1).astype(np.float32)

        if mask_f0 is not None:
            m0 = (
                cv2.resize(mask_f0.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                if mask_f0.shape[:2] != (H, W)
                else mask_f0.astype(bool)
            )
            keep = [
                [x, y]
                for x, y in pts
                if m0[int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))]
            ]
            if len(keep) >= 8:
                pts = np.array(keep, dtype=np.float32)

        tracks = np.zeros((pts.shape[0], F_len, 2), dtype=np.float32)
        tracks[:, 0, :] = pts
        cur = pts.copy()
        for t in range(F_len - 1):
            flow = cv2.calcOpticalFlowFarneback(grays[t], grays[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            xi = np.clip(np.round(cur[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(cur[:, 1]).astype(int), 0, H - 1)
            cur = cur + flow[yi, xi]
            cur[:, 0] = np.clip(cur[:, 0], 0, W - 1)
            cur[:, 1] = np.clip(cur[:, 1], 0, H - 1)
            tracks[:, t + 1, :] = cur
        return torch.from_numpy(tracks)

    @staticmethod
    def _similarity_scores_from_tracklets(t_gen: torch.Tensor, t_ref: torch.Tensor) -> Dict[str, float]:
        """
        Compute bidirectional Motion Fidelity from CoTracker3 tracklets (N, T, 2) and (M, T, 2)
        following Yatim et al. (CVPR 2024):
            d[n, t] = track[n, t+1] - track[n, t]
            u[n, t] = d[n, t] / ||d[n, t]||_2   (zero vector when ||d|| <= 1e-4)
            S[n, m] = mean_t <u_gen[n, t], u_ref[m, t]>
            motion_fidelity = 0.5 * (mean_n max_m S[n, m] + mean_m max_n S[n, m])
        """
        min_t = min(t_gen.shape[1], t_ref.shape[1])
        d1 = t_gen[:, 1:min_t] - t_gen[:, : min_t - 1]  # (N, T-1, 2)
        d2 = t_ref[:, 1:min_t] - t_ref[:, : min_t - 1]  # (M, T-1, 2)

        n1 = d1.norm(dim=-1, keepdim=True)
        n2 = d2.norm(dim=-1, keepdim=True)
        u1 = torch.where(n1 > 1e-4, d1 / n1.clamp(min=1e-4), torch.zeros_like(d1))
        u2 = torch.where(n2 > 1e-4, d2 / n2.clamp(min=1e-4), torch.zeros_like(d2))
        sim_frame = torch.einsum("ntc,mtc->nmt", u1, u2).mean(dim=-1)
        gen_to_ref = sim_frame.max(dim=1)[0].mean()
        ref_to_gen = sim_frame.max(dim=0)[0].mean()
        sym_frame_cos = float((0.5 * (gen_to_ref + ref_to_gen)).item())

        return {
            "motion_fidelity": sym_frame_cos,
        }

    def compute_motion_fidelity(
        self,
        ref_frames_rgb: np.ndarray,
        gen_frames_rgb: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        min_f = min(ref_frames_rgb.shape[0], gen_frames_rgb.shape[0])
        ref_v = ref_frames_rgb[:min_f]
        gen_v = gen_frames_rgb[:min_f]

        if self.cotracker is not None:
            t_ref = self._extract_cotracker_tracklets(ref_v)
            t_gen = self._extract_cotracker_tracklets(gen_v)
            backend = "cotracker3"
        else:
            t_ref = self._extract_farneback_tracklets(ref_v)
            t_gen = self._extract_farneback_tracklets(gen_v)
            backend = "farneback"

        res = self._similarity_scores_from_tracklets(t_gen, t_ref)
        res["tracker_backend"] = backend

        if masks is not None and masks.shape[0] > 0:
            obj_scores = []
            for k in range(masks.shape[0]):
                if self.cotracker is not None:
                    tr_k = self._extract_cotracker_tracklets(ref_v, mask_f0=masks[k, 0])
                    tg_k = self._extract_cotracker_tracklets(gen_v, mask_f0=masks[k, 0])
                else:
                    tr_k = self._extract_farneback_tracklets(ref_v, mask_f0=masks[k, 0])
                    tg_k = self._extract_farneback_tracklets(gen_v, mask_f0=masks[k, 0])
                obj_scores.append(self._similarity_scores_from_tracklets(tg_k, tr_k)["motion_fidelity"])
            res["object_motion_fidelity"] = float(np.mean(obj_scores))

        return res

    def evaluate_pair(
        self,
        ref_frames_rgb: np.ndarray,
        gen_frames_rgb: np.ndarray,
        target_prompt: str,
        masks: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        text_sim, temp_cons = self.compute_clip_metrics(gen_frames_rgb, target_prompt)
        mf = self.compute_motion_fidelity(ref_frames_rgb, gen_frames_rgb, masks=masks)
        out = {
            "text_sim": text_sim,
            "motion_fid": mf["motion_fidelity"],
            "temp_cons": temp_cons,
            "tracker_backend": mf["tracker_backend"],
        }
        if "object_motion_fidelity" in mf:
            out["object_motion_fid"] = mf["object_motion_fidelity"]
        return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate MultiMotion video quality metrics")
    parser.add_argument("--ref_video", type=str, required=True)
    parser.add_argument("--gen_video", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--masks_npz", type=str, default=None)
    parser.add_argument(
        "--clip_path",
        type=str,
        default="checkpoints/clip-vit-base-patch32",
    )
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    ref_frames = load_video_frames(args.ref_video)
    gen_frames = load_video_frames(args.gen_video)
    masks = None
    if args.masks_npz:
        from multimotion.mask_decomposition import load_masks_npz
        masks = load_masks_npz(args.masks_npz)

    evaluator = VideoEvaluator(clip_model_path=args.clip_path)
    metrics = evaluator.evaluate_pair(ref_frames, gen_frames, args.prompt, masks=masks)
    print(json.dumps(metrics, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
