"""MultiMotion: Training-Free Multi-Subject Video Motion Transfer (Wan2.2-TI2V-5B & CogVideoX-5B-I2V)."""

from multimotion.cogvideox_pipeline import (
    CogVideoXConfig,
    CogVideoXMotionProcessor,
    CogVideoXMultiMotionPipeline,
    build_cogvideox_mdma_parts,
)
from multimotion.mask_decomposition import (
    DecomposedMasks,
    SAM2MaskExtractor,
    compute_decoupled_motion_regions,
    decompose_pixel_masks,
    downsample_masks_to_patch_space,
    load_masks_npz,
    save_masks_npz,
)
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
from multimotion.rectpc_solver import (
    RectPCSolver,
    build_solver,
    build_wan_flow_sigmas,
)
from multimotion.wan22_pipeline import (
    Wan22Config,
    Wan22CrossAttnMDMAProcessor,
    Wan22MultiMotionPipeline,
    Wan22SelfAttnProcessor,
    build_wan22_mdma_mask,
)

__all__ = [
    "Wan22Config",
    "Wan22MultiMotionPipeline",
    "Wan22SelfAttnProcessor",
    "Wan22CrossAttnMDMAProcessor",
    "build_wan22_mdma_mask",
    "CogVideoXConfig",
    "CogVideoXMultiMotionPipeline",
    "CogVideoXMotionProcessor",
    "build_cogvideox_mdma_parts",
    "DecomposedMasks",
    "SAM2MaskExtractor",
    "compute_decoupled_motion_regions",
    "decompose_pixel_masks",
    "downsample_masks_to_patch_space",
    "load_masks_npz",
    "save_masks_npz",
    "RectPCSolver",
    "build_solver",
    "build_wan_flow_sigmas",
    "amf_from_logits",
    "build_cross_frame_key_masks",
    "build_warped_gaussian_noise",
    "compute_dis_flows_and_camera_scale",
    "compute_mask_aware_amf_loss",
    "compute_mta_loss",
    "compute_video_attention_logits",
    "find_phrase_token_indices",
    "make_patch_coords",
    "prepare_latent_and_patch_masks",
    "resize_and_sort_pixel_masks",
]
