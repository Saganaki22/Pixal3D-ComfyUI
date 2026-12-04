"""Runs Pixal3D image-to-3D generation for one image."""
from __future__ import annotations

import torch
from PIL import Image

import comfy.model_management as model_management

from .camera import estimate_camera_params
from .constants import LOGGER
from .handle import Pixal3DHandle, Pixal3DResult
from .image_utils import _pad_to_square, _pil_has_useful_alpha
from .memory import _release_cached_memory, _uses_low_vram_staging, estimate_inference_memory_required
from .pipeline_setup import _move_rembg_model, _rembg_is_disabled


def run_pixal3d(
    handle: Pixal3DHandle,
    image: Image.Image,
    seed: int = 42,
    pipeline_type: str = "1024_cascade",
    background_mode: str = "auto_remove",
    camera_mode: str = "moge",
    manual_camera_angle_x: float = 0.8575560450553894,
    manual_distance: float = 2.0,
    mesh_scale: float = 1.0,
    extend_pixel: int = 0,
    camera_resolution: int = 512,
    steps: int = 12,
    guidance: float = 7.5,
    texture_guidance: float = 1.0,
    max_num_tokens: int = 49152,
    force_offload: bool = False,
    node_id: str | None = None,
) -> Pixal3DResult:
    import comfy.utils

    pbar = comfy.utils.ProgressBar(5, node_id=node_id)
    wrapper_preflight = getattr(getattr(handle, "patcher", None), "model", None)
    pipeline_preflight = getattr(wrapper_preflight, "pipeline", None)
    if pipeline_preflight is not None:
        if background_mode == "auto_remove" and _rembg_is_disabled(pipeline_preflight):
            raise RuntimeError(
                "background_mode=auto_remove needs the RMBG helper model. "
                "Set Pixal3D Model Loader load_rembg=true and provide/download briaai/RMBG-2.0, "
                "or use background_mode=none / keep_alpha."
            )
        if background_mode == "keep_alpha" and image.mode != "RGBA" and _rembg_is_disabled(pipeline_preflight):
            raise RuntimeError(
                "background_mode=keep_alpha received no alpha channel and RMBG is disabled. "
                "Use an RGBA image with alpha, use background_mode=none, or enable load_rembg."
            )

    wrapper = handle.load_for_inference(
        memory_required=estimate_inference_memory_required(pipeline_type, int(max_num_tokens))
    )
    pipeline = wrapper.pipeline
    device = wrapper.active_device

    try:
        model_management.throw_exception_if_processing_interrupted()
        rembg_used = False
        if background_mode == "auto_remove":
            if _rembg_is_disabled(pipeline):
                raise RuntimeError(
                    "background_mode=auto_remove needs the RMBG helper model. "
                    "Either set Pixal3D Model Loader load_rembg=true and download/provide briaai/RMBG-2.0, "
                    "or use background_mode=none / keep_alpha."
                )
            rembg_used = not _pil_has_useful_alpha(image)
            _move_rembg_model(pipeline, device)
            image_preprocessed = pipeline.preprocess_image(image.convert("RGBA" if image.mode == "RGBA" else "RGB"))
            if _uses_low_vram_staging(handle.vram_mode):
                _release_cached_memory()
        elif background_mode == "keep_alpha":
            if not _pil_has_useful_alpha(image):
                if _rembg_is_disabled(pipeline):
                    raise RuntimeError(
                        "background_mode=keep_alpha received no alpha channel and RMBG is disabled. "
                        "Use an RGBA image with alpha, use background_mode=none, or enable load_rembg."
                    )
                LOGGER.warning("background_mode=keep_alpha received no usable alpha channel; using auto_remove.")
                rembg_used = True
                _move_rembg_model(pipeline, device)
                image_preprocessed = pipeline.preprocess_image(image.convert("RGBA" if image.mode == "RGBA" else "RGB"))
                if _uses_low_vram_staging(handle.vram_mode):
                    _release_cached_memory()
            else:
                image_preprocessed = pipeline.preprocess_image(image.convert("RGBA"))
        elif background_mode == "none":
            image_preprocessed = image.convert("RGB")
        else:
            raise ValueError(f"Unsupported background mode: {background_mode}")
        image_preprocessed = _pad_to_square(image_preprocessed).convert("RGB")
        pbar.update_absolute(1, 5)

        if camera_mode == "moge":
            camera_params = estimate_camera_params(
                image_preprocessed,
                wrapper.moge_model,
                device,
                mesh_scale,
                extend_pixel,
                camera_resolution,
                offload_after=_uses_low_vram_staging(handle.vram_mode),
            )
        elif camera_mode == "manual":
            camera_params = {
                "camera_angle_x": float(manual_camera_angle_x),
                "distance": float(manual_distance),
                "mesh_scale": float(mesh_scale),
            }
        else:
            raise ValueError(f"Unsupported camera mode: {camera_mode}")
        pbar.update_absolute(2, 5)

        torch.manual_seed(int(seed))
        ss_sampler_override = {
            "steps": int(steps),
            "guidance_strength": float(guidance),
            "guidance_rescale": 0.7,
            "rescale_t": 5.0,
        }
        shape_sampler_override = {
            "steps": int(steps),
            "guidance_strength": float(guidance),
            "guidance_rescale": 0.5,
            "rescale_t": 3.0,
        }
        tex_sampler_override = {
            "steps": int(steps),
            "guidance_strength": float(texture_guidance),
            "guidance_rescale": 0.0,
            "rescale_t": 3.0,
        }
        pbar.update_absolute(3, 5)

        mesh_list, (shape_slat, tex_slat, resolution) = pipeline.run(
            image_preprocessed,
            camera_params=camera_params,
            seed=int(seed),
            sparse_structure_sampler_params=ss_sampler_override,
            shape_slat_sampler_params=shape_sampler_override,
            tex_slat_sampler_params=tex_sampler_override,
            preprocess_image=False,
            return_latent=True,
            pipeline_type=pipeline_type,
            max_num_tokens=int(max_num_tokens),
        )
        pbar.update_absolute(5, 5)
        mesh = mesh_list[0]
        result = Pixal3DResult(
            mesh=mesh,
            shape_slat=None,
            tex_slat=None,
            resolution=int(resolution),
            attr_layout=dict(pipeline.pbr_attr_layout),
            camera_params=camera_params,
            rembg_image=image_preprocessed.copy(),
            rembg_used=rembg_used,
        )
        del shape_slat, tex_slat, mesh_list
        _release_cached_memory()
        return result
    except torch.OutOfMemoryError:
        LOGGER.warning("Pixal3D hit CUDA OOM; offloading the active handle before re-raising.")
        handle.offload()
        _release_cached_memory()
        raise
    finally:
        if force_offload:
            handle.offload()
