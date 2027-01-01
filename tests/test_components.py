"""
Unit tests for MultiMotion core mathematical and dual-backbone components:
1. Motion Region Decoupling (Eq. 1) & Adaptive Occlusion IoU (Eq. 10).
2. Causal 3D-VAE mask alignment to DiT patch space.
3. RectPC Solver (Eq. 11-12, Alg. 1): straight-flow exactness and nonlinear ODE reversibility.
4. Shared Motion Guidance: left-to-right mask sorting, marginal-preserving warped Gaussian noise,
   MTA-Loss gradient flow, and occlusion-aware balanced Mask-AMF loss.
5. Wan2.2-TI2V-5B Attention Processors: V2V-Logit Transfer zero Value leakage & attn2 MDMA isolation.
6. CogVideoX-5B-I2V Motion Processor: Block-Flash MDMA exact equivalence vs dense masked SDPA &
   foreground-only injection isolation.
7. Config single-source-of-truth: all YAML configs match their dataclass defaults field-for-field.
"""

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from multimotion.cogvideox_pipeline import (
    CogVideoXConfig,
    CogVideoXMotionProcessor,
    build_cogvideox_mdma_parts,
)
from multimotion.mask_decomposition import (
    compute_decoupled_motion_regions,
    decompose_pixel_masks,
)
from multimotion.motion_guidance import (
    amf_from_logits,
    build_cross_frame_key_masks,
    build_warped_gaussian_noise,
    compute_mask_aware_amf_loss,
    compute_mta_loss,
    compute_video_attention_logits,
    make_patch_coords,
    resize_and_sort_pixel_masks,
)
from multimotion.rectpc_solver import build_solver
from multimotion.video_utils import overlay_masks_on_video
from multimotion.wan22_pipeline import (
    Wan22Config,
    Wan22CrossAttnMDMAProcessor,
    Wan22SelfAttnProcessor,
    build_wan22_mdma_mask,
)


class _DummyTokenizer:
    """Minimal word-level tokenizer for deterministic offline MDMA unit tests."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = []
        for tok in text.lower().replace(".", "").split():
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab) + 1
            ids.append(self.vocab[tok])
        return ids


class _MockAttn(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Identity()])


def test_motion_region_decoupling_and_iou():
    print("[test] Motion Region Decoupling (Eq. 1) & Occlusion IoU (Eq. 10)...")
    patch_masks = torch.zeros((2, 3, 4), dtype=torch.bool)
    patch_masks[0, :, 0] = True
    patch_masks[0, :, 1] = True
    patch_masks[1, 0, 2:4] = True
    patch_masks[1, 1, 1:3] = True
    patch_masks[1, 2, 0:2] = True

    decoupled, iou = compute_decoupled_motion_regions(patch_masks)
    assert decoupled.shape == (2, 3, 3, 4)
    assert iou.shape == (2, 3, 3)
    assert torch.equal(decoupled[0, 0, 0], torch.tensor([True, True, False, False]))
    assert abs(iou[0, 0, 0].item() - 0.0) < 1e-5
    assert torch.equal(decoupled[0, 0, 1], torch.tensor([True, False, False, False]))
    assert abs(iou[0, 0, 1].item() - (1.0 / 3.0)) < 1e-5
    assert not decoupled[0, 0, 2].any()
    assert abs(iou[0, 0, 2].item() - 1.0) < 1e-5
    print("  PASS")


def test_causal_vae_mask_alignment():
    print("[test] Causal 3D-VAE 49-frame -> 13-latent-frame mask alignment...")
    pixel_masks = np.zeros((2, 49, 480, 704), dtype=bool)
    pixel_masks[0, :, 100:220, 80:220] = True
    pixel_masks[1, :, 240:380, 420:620] = True

    dm = decompose_pixel_masks(pixel_masks, num_latent_frames=13, patches_h=15, patches_w=22)
    assert dm.patch_masks.shape == (2, 13, 330)
    assert dm.bg_patch_mask.shape == (13, 330)
    assert dm.decoupled_masks.shape == (2, 13, 13, 330)
    assert dm.occlusion_iou.shape == (2, 13, 13)
    assert dm.occlusion_iou.max().item() == 0.0
    assert torch.equal(dm.bg_patch_mask, ~(dm.patch_masks[0] | dm.patch_masks[1]))
    print("  PASS")


def test_rectpc_solver_exactness_and_reversibility():
    print("[test] RectPC Solver straight-flow exactness & nonlinear ODE inversion-reconstruction MSE...")
    torch.manual_seed(0)
    x0 = torch.randn(1, 4, 2, 4, 4)
    eps = torch.randn_like(x0)
    v_const = eps - x0

    for solver_name in ["ddim", "dpm++", "unipc", "rectpc"]:
        solver = build_solver(solver_name, num_inference_steps=20, flow_shift=5.0)
        solver.reset("invert")
        x = x0.clone()
        for _ in range(20):
            x = solver.step(v_const, x, model_fn=lambda xm, tm: v_const)
        solver.reset("denoise")
        for _ in range(20):
            x = solver.step(v_const, x, model_fn=lambda xm, tm: v_const)
        rec_err = (x - x0).abs().max().item()
        assert rec_err < 1e-4, f"{solver_name} failed straight flow test: err={rec_err}"

    dim = 16
    A = 0.4 * torch.randn(dim, dim) / math.sqrt(dim)
    b = 0.8 * torch.randn(dim)
    c = 0.5 * torch.randn(dim)

    def v_nonlin(x_state: torch.Tensor, t_val: float) -> torch.Tensor:
        s = t_val / 1000.0
        return x_state @ A.T + b * math.sin(math.pi * s) + c * torch.tanh(0.5 * x_state)

    x_init = torch.randn(4, dim)
    for solver_name in ["ddim", "dpm++", "unipc", "rectpc"]:
        solver = build_solver(solver_name, num_inference_steps=25, flow_shift=5.0)
        ts_inv = solver.reset("invert")
        x = x_init.clone()
        for t_val in ts_inv:
            x = solver.step(v_nonlin(x, float(t_val)), x, model_fn=v_nonlin)
        ts_den = solver.reset("denoise")
        for t_val in ts_den:
            x = solver.step(v_nonlin(x, float(t_val)), x, model_fn=v_nonlin)
        mse = torch.mean((x - x_init) ** 2).item()
        assert math.isfinite(mse) and mse < 1e-2
    print("  PASS")


def test_motion_guidance_mta_and_warped_noise():
    print("[test] Shared motion_guidance: L-to-R sorting, warped noise N(0,1), MTA-Loss & occlusion Mask-AMF...")
    # 1) Left-to-right sorting & overlay_masks_on_video cross-resolution/frame-count resampling
    raw = np.zeros((2, 5, 16, 32), dtype=bool)
    raw[0, :, 4:12, 20:30] = True  # right object stored first
    raw[1, :, 4:12, 2:10] = True   # left object stored second
    sorted_m = resize_and_sort_pixel_masks(raw, num_frames=5, height=16, width=32, sort_left_to_right=True)
    assert np.where(sorted_m[0, 0])[1].mean() < np.where(sorted_m[1, 0])[1].mean()
    vis_ov = overlay_masks_on_video(np.zeros((7, 24, 40, 3), dtype=np.uint8), raw)
    assert vis_ov.shape == (7, 24, 40, 3) and vis_ov.max() > 0

    # 2) Marginal-preserving warped Gaussian noise
    F_l, C_l, H_l, W_l = 4, 16, 12, 16
    flows = [np.zeros((H_l, W_l, 2), dtype=np.float32) + np.array([1.0, -1.0], dtype=np.float32) for _ in range(F_l - 1)]
    masks_lat = np.zeros((2, F_l, H_l, W_l), dtype=bool)
    masks_lat[0, :, 2:6, 2:6] = True
    masks_lat[1, :, 6:10, 8:12] = True
    noise_cog = build_warped_gaussian_noise(
        flows, masks_lat, F_l, C_l, H_l, W_l, rho=0.85, mask_warp=True, seed=42, device=torch.device("cpu"), layout="bftchw"
    )
    assert noise_cog.shape == (1, F_l, C_l, H_l, W_l)
    assert abs(noise_cog.mean().item()) < 0.1 and abs(noise_cog.std().item() - 1.0) < 0.1

    noise_wan = build_warped_gaussian_noise(
        flows, masks_lat, F_l, C_l, H_l, W_l, rho=0.85, mask_warp=True, seed=42, device=torch.device("cpu"), layout="bcfhw"
    )
    assert noise_wan.shape == (1, C_l, F_l, H_l, W_l)

    # 3) Single-GEMM logits identity, MTA-Loss & occlusion-aware Mask-AMF gradient flow
    torch.manual_seed(7)
    H, F_p, h_p, w_p, D = 4, 3, 4, 4, 8
    S = h_p * w_p
    N = F_p * S
    q = torch.randn(1, H, N, D, requires_grad=True)
    k = torch.randn(1, H, N, D, requires_grad=True)
    lg = compute_video_attention_logits(q, k, F_p, S)
    lg_naive = (torch.matmul(q[0].float(), k[0].float().transpose(-1, -2)) / math.sqrt(D)).mean(dim=0)
    lg_naive = lg_naive.view(F_p, S, F_p, S).permute(0, 2, 1, 3)
    assert torch.allclose(lg, lg_naive, atol=1e-5)

    coords = make_patch_coords(h_p, w_p, torch.device("cpu"))
    m_tight = torch.zeros((2, F_p, S), dtype=torch.bool)
    m_tight[0, :, :4] = True
    m_tight[1, :, 12:] = True
    m_dil = m_tight.clone()
    m0_dil = m_dil[:, 0].float()
    bg_tight = ~m_tight.any(dim=0)
    bg0 = bg_tight[0].float()

    decoupled, occ_iou = compute_decoupled_motion_regions(m_tight)
    obj_key_masks, bg_key_mask = build_cross_frame_key_masks(m_tight, m_dil, bg_tight)
    occ_w = torch.exp(-2.0 * occ_iou)

    # Verify Eq. 3 zero inter-object Key leakage: perturbing Obj 1's keys must not affect Obj 0's AMF!
    lg_pert = lg.detach().clone()
    lg_pert[:, :, :, 12:] += 1000.0
    ref_obj0 = amf_from_logits(lg.detach() + 0.5, coords, temp=2.0, argmax=True, key_mask=obj_key_masks[0])
    ref_obj0_pert = amf_from_logits(lg_pert + 0.5, coords, temp=2.0, argmax=True, key_mask=obj_key_masks[0])
    assert torch.allclose(ref_obj0, ref_obj0_pert, atol=1e-6), "Eq. 3 Key mask leaked Obj 1 keys into Obj 0!"

    ref_obj_amfs = [
        amf_from_logits(lg.detach() + 0.5, coords, temp=2.0, argmax=True, key_mask=obj_key_masks[i]) for i in range(2)
    ]
    ref_bg_amf = amf_from_logits(lg.detach() + 0.5, coords, temp=2.0, argmax=True, key_mask=bg_key_mask)
    obj_active = [decoupled[i] & (torch.norm(ref_obj_amfs[i], dim=-1) > 0) for i in range(2)]
    bg_active = bg_tight.unsqueeze(1).expand(F_p, F_p, S) & (torch.norm(ref_bg_amf, dim=-1) > 0)

    # Verify exact numerical equivalence between fast active-query Eq. 3 loss and full dense masked softmax
    l_amf = compute_mask_aware_amf_loss(
        lg, coords, ref_obj_amfs, ref_bg_amf, obj_active, bg_active,
        obj_key_masks, bg_key_mask, temp=2.0, cam_scale=0.5, occlusion_weights=occ_w,
    )
    dense_obj_losses = []
    for i in range(2):
        mk = obj_active[i]
        if mk.any():
            gen_i = amf_from_logits(lg, coords, temp=2.0, argmax=False, key_mask=obj_key_masks[i])
            dsq = (gen_i - ref_obj_amfs[i]).pow(2).mean(dim=-1)
            wi = occ_w[i].unsqueeze(-1).expand_as(dsq)
            dense_obj_losses.append((dsq[mk] * wi[mk]).sum() / wi[mk].sum().clamp_min(1e-6))
    l_amf_dense = sum(dense_obj_losses) / max(len(dense_obj_losses), 1)
    if bg_active.any():
        gen_bg = amf_from_logits(lg, coords, temp=2.0, argmax=False, key_mask=bg_key_mask)
        l_amf_dense = l_amf_dense + (0.25 * 0.5 + 0.10) * (gen_bg - ref_bg_amf).pow(2).mean(dim=-1)[bg_active].mean()
    assert torch.allclose(l_amf, l_amf_dense, atol=1e-5), f"Fast vs dense Eq. 3 mismatch: {l_amf} vs {l_amf_dense}"

    # Verify mask_target_keys=False mode (Eq. 3 key-masked ref AMF + full-frame target softmax)
    l_amf_full_tgt = compute_mask_aware_amf_loss(
        lg, coords, ref_obj_amfs, ref_bg_amf, obj_active, bg_active,
        obj_key_masks, bg_key_mask, temp=2.0, cam_scale=0.5, occlusion_weights=occ_w,
        mask_target_keys=False,
    )
    gen_full = amf_from_logits(lg, coords, temp=2.0, argmax=False, key_mask=None)
    dense_full_losses = []
    for i in range(2):
        mk = obj_active[i]
        if mk.any():
            dsq = (gen_full - ref_obj_amfs[i]).pow(2).mean(dim=-1)
            wi = occ_w[i].unsqueeze(-1).expand_as(dsq)
            dense_full_losses.append((dsq[mk] * wi[mk]).sum() / wi[mk].sum().clamp_min(1e-6))
    l_amf_full_dense = sum(dense_full_losses) / max(len(dense_full_losses), 1)
    if bg_active.any():
        l_amf_full_dense = l_amf_full_dense + (0.25 * 0.5 + 0.10) * (gen_full - ref_bg_amf).pow(2).mean(dim=-1)[bg_active].mean()
    assert torch.allclose(l_amf_full_tgt, l_amf_full_dense, atol=1e-5), "Fast vs dense full-target AMF mismatch"

    l_mta = compute_mta_loss(lg, m_tight, m0_dil, bg_tight, bg0, temp=2.0, bidirectional=True)
    total = l_amf + l_mta
    assert torch.isfinite(total) and total.item() > 0.0
    total.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    assert k.grad is not None and torch.isfinite(k.grad).all() and k.grad.abs().sum() > 0
    print(f"  PASS (l_amf={l_amf.item():.4f}, l_mta={l_mta.item():.4f}, exact Eq.3 parity verified)")


def test_wan22_v2v_logit_transfer_and_mdma():
    print("[test] Wan2.2 V2V-Logit Transfer (zero V leak) & attn2 Cross-Attention MDMA isolation...")
    torch.manual_seed(11)
    dim, heads, N_vid = 32, 4, 12
    attn1 = _MockAttn(dim, heads)
    sp = Wan22SelfAttnProcessor(block_idx=8)
    alpha = torch.ones((1, 1, N_vid, 1))
    sp.set_logit_alpha(alpha)

    x_ref = torch.randn(1, N_vid, dim)
    x_tgt = torch.randn(1, N_vid, dim)
    sp.copy_ref = True
    _ = sp(attn1, x_ref)
    sp.copy_ref = False

    # Pure V2V-Logit Transfer uses ONLY target V_gen (if target V is zeroed, output must be exact zero!)
    sp.inject_on = True
    out_normal = sp(attn1, x_tgt)
    assert torch.isfinite(out_normal).all() and out_normal.abs().sum() > 0
    with torch.no_grad():
        attn1.to_v.weight.zero_()
    out_zero_v = sp(attn1, x_tgt)
    assert out_zero_v.abs().max().item() < 1e-6, "V2V-Logit Transfer leaked reference V!"

    # Test attn2 Cross-Attention MDMA strict object isolation
    tok = _DummyTokenizer()
    prompt = "A sheep and a badger are playing"
    text_len = 10
    patch_masks = torch.zeros((2, 2, 3, 2), dtype=torch.bool)
    patch_masks[0, :, :, 0] = True  # obj 0 ("sheep") = left column (6 tokens)
    patch_masks[1, :, :, 1] = True  # obj 1 ("badger") = right column (6 tokens)
    mdma_mask = build_wan22_mdma_mask(tok, prompt, text_len, patch_masks, ["sheep", "badger"], torch.device("cpu"))
    assert mdma_mask is not None and mdma_mask.shape == (1, 1, 12, text_len)

    attn2 = _MockAttn(dim, heads)
    cp = Wan22CrossAttnMDMAProcessor()
    cp.attn_mask = mdma_mask
    cp.mdma_active = True

    vid_h = torch.randn(1, 12, dim)
    txt_h1 = torch.randn(1, text_len, dim)
    txt_h2 = txt_h1.clone()
    badger_pos = [i for i, w in enumerate(prompt.lower().split()) if w == "badger"][0]
    txt_h2[:, badger_pos, :] += 50.0  # huge perturbation on "badger" token

    o1 = cp(attn2, vid_h, txt_h1)
    o2 = cp(attn2, vid_h, txt_h2)
    sheep_tokens = patch_masks[0].reshape(-1)
    badger_tokens = patch_masks[1].reshape(-1)
    assert (o1[0, sheep_tokens] - o2[0, sheep_tokens]).abs().max().item() < 1e-4
    assert (o1[0, badger_tokens] - o2[0, badger_tokens]).abs().max().item() > 1e-2
    print("  PASS")


def test_cogvideox_block_flash_mdma_and_fg_injection():
    print("[test] CogVideoX Block-Flash MDMA exact equivalence vs dense mask & FG-only injection...")
    torch.manual_seed(19)
    dim, heads, text_len = 32, 4, 8
    patch_masks = torch.zeros((2, 2, 2, 3), dtype=torch.bool)
    patch_masks[0, :, :, 0] = True  # 4 exclusive obj0 video tokens
    patch_masks[1, :, :, 2] = True  # 4 exclusive obj1 video tokens (middle col = 4 bg tokens)
    N_vid = 12

    tok = _DummyTokenizer()
    prompt = "A sheep and a badger are playing now"
    parts = build_cogvideox_mdma_parts(tok, prompt, text_len, patch_masks, ["sheep", "badger"], torch.device("cpu"))
    assert parts is not None

    total = text_len + N_vid
    dense_mask = torch.full((1, 1, total, total), float("-inf"))
    for q_idx, k_idx in parts["groups"]:
        if q_idx.numel() == 0:
            continue
        if k_idx is None:
            dense_mask[:, :, q_idx, :] = 0.0
        else:
            dense_mask[:, :, q_idx[:, None], k_idx[None, :]] = 0.0

    attn = _MockAttn(dim, heads)
    proc = CogVideoXMotionProcessor(block_idx=0)
    proc.mdma_parts = parts
    vid = torch.randn(1, N_vid, dim)
    enc = torch.randn(1, text_len, dim)

    proc.mdma_active = True
    v_fast, e_fast = proc(attn, vid, enc, attention_mask=None, image_rotary_emb=None)
    proc.mdma_active = False
    v_dense, e_dense = proc(attn, vid, enc, attention_mask=dense_mask, image_rotary_emb=None)
    assert torch.allclose(v_fast, v_dense, atol=1e-5), f"vid diff: {(v_fast - v_dense).abs().max().item()}"
    assert torch.allclose(e_fast, e_dense, atol=1e-5), f"enc diff: {(e_fast - e_dense).abs().max().item()}"

    fg = patch_masks.any(dim=0).reshape(1, 1, N_vid, 1).float()
    proc.set_maps(None, None, fg * 0.5)
    proc.copy_qkv = True
    _ = proc(attn, torch.randn_like(vid), enc)
    proc.copy_qkv = False
    proc.inject_qkv = True
    v_inj, _ = proc(attn, vid, enc)
    assert torch.isfinite(v_inj).all()
    print("  PASS")


def test_all_yamls_match_dataclasses():
    print("[test] All YAML configs match their dataclass defaults field-for-field...")
    cfg_dir = Path(__file__).resolve().parent.parent / "configs"

    c_wan22, _ = Wan22Config.from_yaml(cfg_dir / "wan22_i2v.yaml")
    assert asdict(c_wan22) == asdict(Wan22Config()), "Mismatch in configs/wan22_i2v.yaml!"

    c_cog, _ = CogVideoXConfig.from_yaml(cfg_dir / "cogvideox_i2v.yaml")
    assert asdict(c_cog) == asdict(CogVideoXConfig()), "Mismatch in configs/cogvideox_i2v.yaml!"
    print("  PASS (wan22_i2v.yaml, cogvideox_i2v.yaml)")


if __name__ == "__main__":
    test_motion_region_decoupling_and_iou()
    test_causal_vae_mask_alignment()
    test_rectpc_solver_exactness_and_reversibility()
    test_motion_guidance_mta_and_warped_noise()
    test_wan22_v2v_logit_transfer_and_mdma()
    test_cogvideox_block_flash_mdma_and_fg_injection()
    test_all_yamls_match_dataclasses()
    print("\nALL UNIT TESTS PASSED!")
