"""Exports a Pixal3D result to a textured GLB in the ComfyUI output folder."""
from __future__ import annotations

import gc
import re
import time
from pathlib import Path

import numpy as np

import comfy.model_management as model_management
import folder_paths

from .env import ensure_cuda_aliases
from .handle import Pixal3DResult


def export_glb(
    result: Pixal3DResult,
    decimation_target: int = 1000000,
    texture_size: int = 4096,
    remesh: bool = True,
    filename_prefix: str = "pixal3d",
) -> str:
    ensure_cuda_aliases()
    import o_voxel

    model_management.throw_exception_if_processing_interrupted()
    mesh = result.mesh
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=result.attr_layout,
        grid_size=result.resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=int(decimation_target),
        texture_size=int(texture_size),
        remesh=bool(remesh),
        remesh_band=1,
        remesh_project=0,
        use_tqdm=True,
    )

    rot = np.array(
        [
            [-1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    glb.apply_transform(rot)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    raw_prefix = str(filename_prefix or "").strip().replace("\\", "/")
    if raw_prefix.startswith("/") or re.match(r"^[a-zA-Z]:", raw_prefix):
        raise ValueError("filename_prefix must be relative to the ComfyUI output directory.")

    raw_parts = [part.strip() for part in raw_prefix.split("/") if part.strip()]
    if any(part in {".", ".."} for part in raw_parts):
        raise ValueError("filename_prefix cannot contain '.' or '..' path components.")

    safe_parts = [
        re.sub(r"[^0-9a-zA-Z_.-]+", "_", part).strip("._")
        for part in raw_parts
    ]
    safe_parts = [part for part in safe_parts if part]
    if not safe_parts:
        safe_parts = ["pixal3d"]

    output_dir = Path(folder_paths.get_output_directory()).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir.joinpath(*safe_parts[:-1], f"{safe_parts[-1]}_{timestamp}.glb").resolve()
    try:
        output_path.relative_to(output_dir)
    except ValueError as exc:
        raise ValueError("filename_prefix must stay inside the ComfyUI output directory.") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output_path), extension_webp=False)
    gc.collect()
    model_management.soft_empty_cache()
    return str(output_path)
