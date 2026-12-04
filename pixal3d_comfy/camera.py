"""MoGe loading and camera FOV/distance estimation."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from PIL import Image

from .constants import DEFAULT_MOGE_REPO
from .memory import _release_cached_memory
from .model_paths import resolve_native_comfy_moge_path


def _native_comfy_moge_v2_vitl_config() -> dict[str, Any]:
    head_common = {
        "dim_in": [1024, 256, 128, 64, 32],
        "dim_res_blocks": [1024, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    }
    return {
        "encoder": {
            "backbone": "dinov2_vitl14",
            "intermediate_layers": [5, 11, 17, 23],
            "dim_out": 1024,
        },
        "neck": {
            "dim_in": [1026, 2, 2, 2, 2],
            "dim_out": None,
            "dim_res_blocks": [1024, 256, 128, 64, 32],
            "num_res_blocks": [0, 2, 2, 2, 0],
            "res_block_in_norm": "none",
            "res_block_hidden_norm": "none",
            "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
        },
        "points_head": {**head_common, "dim_out": [None, None, None, None, 3]},
        "normal_head": {**head_common, "dim_out": [None, None, None, None, 3]},
        "mask_head": {**head_common, "dim_out": [None, None, None, None, 1]},
        "scale_head": {"dims": [1024, 1024, 1024, 1]},
        "remap_output": "exp",
        "num_tokens_range": [1200, 3600],
    }


def load_moge_model(
    model_name: str = DEFAULT_MOGE_REPO,
    download_if_missing: bool = False,
    hf_endpoint: str = "",
):
    import comfy.utils
    from moge.model.v2 import MoGeModel

    model_path = resolve_native_comfy_moge_path(
        model_name,
        download_if_missing,
        hf_endpoint,
    )
    state_dict = comfy.utils.load_torch_file(model_path)
    model = MoGeModel(**_native_comfy_moge_v2_vitl_config())
    if str(model_path).lower().endswith("_fp16.safetensors"):
        model.to(dtype=torch.float16)
    load_result = model.load_state_dict(state_dict, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Native ComfyUI MoGe safetensors did not match the expected MoGe v2 ViT-L architecture.\n"
            f"Missing keys: {load_result.missing_keys[:12]}\n"
            f"Unexpected keys: {load_result.unexpected_keys[:12]}"
        )
    model.eval()
    if hasattr(model, "enable_pytorch_native_sdpa"):
        model.enable_pytorch_native_sdpa()
    return model


def compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    focal_length = 16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0))
    f_pixels = focal_length * resolution / 32.0
    return float(f_pixels.item())


def distance_from_fov(camera_angle_x, grid_point, target_point, mesh_scale, image_resolution):
    rotation_matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = grid_point.to(torch.float32) @ rotation_matrix.T
    gp = gp / mesh_scale / 2
    xw, yw = gp[0].item(), gp[1].item()
    xt, yt = float(target_point[0].item()), float(target_point[1].item())
    f_pixels = compute_f_pixels(camera_angle_x, image_resolution)
    x_ndc = xt - image_resolution / 2.0
    distance_x = f_pixels * xw / x_ndc - yw
    return {"distance_from_x": float(distance_x), "f_pixels": float(f_pixels)}


def estimate_camera_params(
    pil_image: Image.Image,
    moge_model: torch.nn.Module,
    device: torch.device,
    mesh_scale: float,
    extend_pixel: int,
    image_resolution: int,
    offload_after: bool,
) -> dict[str, float]:
    if moge_model is None:
        raise RuntimeError("Camera mode is MoGe, but the Pixal3D model was loaded with load_moge=False.")
    moge_model.to(device)
    width, height = pil_image.size
    image_np = np.array(pil_image.convert("RGB")).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).to(device)
    with torch.no_grad():
        output = moge_model.infer(image_tensor)
    if offload_after:
        moge_model.cpu()
        _release_cached_memory()
    intrinsics = output["intrinsics"].squeeze().detach().cpu().numpy()
    fx = float(intrinsics[0, 0] * width)
    camera_angle_x = 2 * math.atan(width / (2 * fx))
    distance = distance_from_fov(
        camera_angle_x,
        torch.tensor([-1.0, 0.0, 0.0]),
        torch.tensor([0 - extend_pixel, image_resolution - 1 + extend_pixel]),
        mesh_scale,
        image_resolution,
    )["distance_from_x"]
    return {"camera_angle_x": float(camera_angle_x), "distance": float(distance), "mesh_scale": float(mesh_scale)}
