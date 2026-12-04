"""Builds a Pixal3D pipeline and wraps it in a Comfy-managed handle."""
from __future__ import annotations

import torch

import comfy.model_management as model_management
import comfy.model_patcher

from .attention import apply_attention_backend
from .camera import load_moge_model
from .comfy_compat import _temporary_comfy_ops
from .constants import (
    DEFAULT_MODEL_REPO,
    DEFAULT_MOGE_REPO,
    IMAGE_COND_CONFIGS,
    LOGGER,
    NAF_MODE_CHOICES,
    NAF_TARGET_SIZE_CHOICES,
    VRAM_MODE_CHOICES,
)
from .env import ensure_cuda_aliases, ensure_pixal3d_source
from .handle import Pixal3DHandle, Pixal3DTorchWrapper
from .memory import _uses_comfy_ops, _uses_low_vram_staging, count_comfy_cast_modules
from .model_paths import configure_torch_hub_cache, resolve_model_path
from .pipeline_setup import build_image_cond_model, prepare_pipeline_config


def load_pixal3d_model(
    model_repo: str = DEFAULT_MODEL_REPO,
    moge_repo: str = DEFAULT_MOGE_REPO,
    attention_backend: str = "auto",
    vram_mode: str = "dynamic_vram",
    download_if_missing: bool = False,
    load_moge: bool = True,
    load_rembg: bool = False,
    naf_mode: str = "fallback_if_missing",
    naf_target_size: str = "upstream",
    preload_naf: bool = False,
    hf_endpoint: str = "",
    pixal3d_repo_path: str = "",
) -> Pixal3DHandle:
    if vram_mode not in VRAM_MODE_CHOICES:
        raise ValueError(f"Unsupported VRAM mode: {vram_mode}")
    if naf_mode not in NAF_MODE_CHOICES:
        raise ValueError(f"Unsupported NAF mode: {naf_mode}")
    if naf_target_size not in NAF_TARGET_SIZE_CHOICES:
        raise ValueError(f"Unsupported NAF target size: {naf_target_size}")
    source_root = ensure_pixal3d_source(pixal3d_repo_path)
    configure_torch_hub_cache()
    ensure_cuda_aliases()
    use_comfy_ops = _uses_comfy_ops(vram_mode)
    use_low_vram_staging = _uses_low_vram_staging(vram_mode)
    if use_comfy_ops:
        LOGGER.info("Building Pixal3D with Comfy/Aimdo-aware torch.nn ops for DynamicVRAM.")
    if vram_mode == "hybrid_low_vram":
        LOGGER.info("Using hybrid low-VRAM mode: Comfy/Aimdo-aware modules with native Pixal3D stage offload.")

    model_path = resolve_model_path(model_repo, download_if_missing, hf_endpoint)
    with _temporary_comfy_ops(use_comfy_ops):
        resolved_backend = apply_attention_backend(attention_backend)
        from pixal3d.pipelines import Pixal3DImageTo3DPipeline

        LOGGER.info("Loading Pixal3D pipeline from %s with %s", model_path, resolved_backend)
        pipeline_config = prepare_pipeline_config(model_path, download_if_missing, load_rembg, hf_endpoint)
        pipeline = Pixal3DImageTo3DPipeline.from_pretrained(model_path, config_file=pipeline_config)
        pipeline.low_vram = use_low_vram_staging
        shared_dino_models: dict[str, torch.nn.Module] = {}

        pipeline.image_cond_model_ss = build_image_cond_model(
            IMAGE_COND_CONFIGS["ss"],
            download_if_missing,
            hf_endpoint,
            naf_mode,
            naf_target_size,
            use_low_vram_staging,
            shared_dino_models,
        )
        pipeline.image_cond_model_shape_512 = build_image_cond_model(
            IMAGE_COND_CONFIGS["shape_512"],
            download_if_missing,
            hf_endpoint,
            naf_mode,
            naf_target_size,
            use_low_vram_staging,
            shared_dino_models,
        )
        pipeline.image_cond_model_shape_1024 = build_image_cond_model(
            IMAGE_COND_CONFIGS["shape_1024"],
            download_if_missing,
            hf_endpoint,
            naf_mode,
            naf_target_size,
            use_low_vram_staging,
            shared_dino_models,
        )
        pipeline.image_cond_model_tex_1024 = build_image_cond_model(
            IMAGE_COND_CONFIGS["tex_1024"],
            download_if_missing,
            hf_endpoint,
            naf_mode,
            naf_target_size,
            use_low_vram_staging,
            shared_dino_models,
        )

    if preload_naf and naf_mode != "strict":
        LOGGER.info("Skipping Pixal3D NAF preload because naf_mode=%s uses fallback when libnatten is unavailable", naf_mode)
    elif preload_naf:
        for attr in ("image_cond_model_shape_512", "image_cond_model_shape_1024", "image_cond_model_tex_1024"):
            model = getattr(pipeline, attr, None)
            if model is not None and getattr(model, "use_naf_upsample", False):
                LOGGER.info("Preloading Pixal3D NAF upsampler for %s", attr)
                model._load_naf()

    moge_model = load_moge_model(moge_repo, download_if_missing, hf_endpoint) if load_moge else None
    wrapper = Pixal3DTorchWrapper(pipeline, moge_model, vram_mode).eval()
    if use_comfy_ops:
        castable, parameterized = count_comfy_cast_modules(wrapper)
        LOGGER.info("Pixal3D DynamicVRAM Aimdo-aware modules: %s/%s parameterized modules", castable, parameterized)
    model_management.archive_model_dtypes(wrapper)
    load_device = model_management.get_torch_device()
    patcher = comfy.model_patcher.CoreModelPatcher(
        wrapper,
        load_device=load_device,
        offload_device=model_management.unet_offload_device(),
    )
    return Pixal3DHandle(
        patcher=patcher,
        model_repo=model_path,
        moge_repo=moge_repo,
        attention_backend=attention_backend,
        resolved_attention_backend=resolved_backend,
        vram_mode=vram_mode,
        source_root=source_root,
    )
