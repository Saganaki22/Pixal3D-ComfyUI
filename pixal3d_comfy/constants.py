"""Shared constants, option lists, and the Pixal3D logger."""
from __future__ import annotations

import logging

LOGGER = logging.getLogger("Pixal3D_ComfyUI")


DEFAULT_MODEL_REPO = "TencentARC/Pixal3D"
DEFAULT_DINO_REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
DEFAULT_REMBG_REPO = "briaai/RMBG-2.0"
DEFAULT_MOGE_REPO = "Comfy-Org/MoGe"
NATIVE_COMFY_MOGE_REPO = "Comfy-Org/MoGe"
NATIVE_COMFY_MOGE_SUBDIR = "geometry_estimation"
NATIVE_COMFY_MOGE_FILES = {
    "moge_1_vitl_fp16.safetensors": "geometry_estimation/moge_1_vitl_fp16.safetensors",
    "moge_2_vitl_normal_fp16.safetensors": "geometry_estimation/moge_2_vitl_normal_fp16.safetensors",
}
NATIVE_COMFY_MOGE_MODEL = "moge_2_vitl_normal_fp16.safetensors"
ATTENTION_CHOICES = ["auto", "flash_attn_2", "flash_attn_3"]
VRAM_MODE_CHOICES = ["dynamic_vram", "hybrid_low_vram", "native_low_vram", "full_gpu"]
NAF_MODE_CHOICES = ["fallback_if_missing", "strict"]
NAF_TARGET_SIZE_CHOICES = ["upstream", "1024", "512", "256", "128"]
COMFY_OPS_VRAM_MODES = {"dynamic_vram", "hybrid_low_vram"}
LOW_VRAM_MODE_CHOICES = {"native_low_vram", "hybrid_low_vram"}
REQUIRED_CUDA_MODULE_GROUPS = (
    ("flex_gemm", ("flex_gemm_ap", "flex_gemm")),
    ("cumesh", ("cumesh_vb", "cumesh")),
    ("o_voxel", ("o_voxel_vb_ap", "o_voxel")),
    ("drtk", ("drtk",)),
)
OPTIONAL_CUDA_MODULES = ("triton", "nvdiffrast.torch", "nvdiffrec_render")

IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": DEFAULT_DINO_REPO,
        "image_size": 512,
        "grid_resolution": 16,
    },
    "shape_512": {
        "model_name": DEFAULT_DINO_REPO,
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "shape_1024": {
        "model_name": DEFAULT_DINO_REPO,
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "tex_1024": {
        "model_name": DEFAULT_DINO_REPO,
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 1024,
    },
}
