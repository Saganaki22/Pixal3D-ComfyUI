"""Pipeline config, RMBG, and image-conditioning model construction."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .constants import DEFAULT_DINO_REPO, DEFAULT_REMBG_REPO, LOGGER
from .model_paths import resolve_helper_model_path


def install_disabled_rembg() -> None:
    from pixal3d.pipelines import rembg

    if hasattr(rembg, "DisabledRMBG"):
        return

    class DisabledRMBG:
        def to(self, _device: str):
            return self

        def cuda(self):
            return self

        def cpu(self):
            return self

        def __call__(self, _image: Image.Image) -> Image.Image:
            raise RuntimeError(
                "Pixal3D built-in background removal is disabled or missing. "
                "Use background_mode=none, pass an RGBA image with alpha and use keep_alpha, "
                "or enable load_rembg and provide/download briaai/RMBG-2.0."
            )

    rembg.DisabledRMBG = DisabledRMBG


def _rembg_is_disabled(pipeline: Any) -> bool:
    return type(getattr(pipeline, "rembg_model", None)).__name__ == "DisabledRMBG"


def _move_rembg_model(pipeline: Any, device: torch.device) -> None:
    rembg_model = getattr(pipeline, "rembg_model", None)
    if rembg_model is not None and not _rembg_is_disabled(pipeline) and hasattr(rembg_model, "to"):
        rembg_model.to(device)


def _cpu_module(module: Any) -> None:
    if isinstance(module, torch.nn.Module):
        try:
            module.cpu()
        except Exception:
            LOGGER.debug("Could not move Pixal3D module to CPU", exc_info=True)


def _offload_low_vram_pipeline_modules(pipeline: Any) -> None:
    for module in getattr(pipeline, "models", {}).values():
        _cpu_module(module)
    for attr in (
        "image_cond_model_ss",
        "image_cond_model_shape_512",
        "image_cond_model_shape_1024",
        "image_cond_model_tex_1024",
        "rembg_model",
    ):
        module = getattr(pipeline, attr, None)
        if module is not None and not (attr == "rembg_model" and _rembg_is_disabled(pipeline)):
            _cpu_module(module)


def prepare_pipeline_config(
    model_path: str,
    download_if_missing: bool,
    load_rembg: bool = False,
    hf_endpoint: str = "",
) -> str:
    model_dir = Path(model_path)
    pipeline_file = model_dir / "pipeline.json"
    data = json.loads(pipeline_file.read_text(encoding="utf-8"))
    rembg_config = data.get("args", {}).setdefault("rembg_model", {})
    rembg_args = rembg_config.setdefault("args", {})
    if load_rembg:
        rembg_repo = rembg_args.get("model_name", DEFAULT_REMBG_REPO) or DEFAULT_REMBG_REPO
        rembg_args["model_name"] = resolve_helper_model_path(
            rembg_repo,
            download_if_missing,
            "Background remover (RMBG)",
            hf_endpoint,
        )
    else:
        install_disabled_rembg()
        rembg_config["name"] = "DisabledRMBG"
        rembg_config["args"] = {}
    generated = model_dir / "_pixal3d_comfy_pipeline.json"
    generated.write_text(json.dumps(data, indent=4), encoding="utf-8")
    return generated.name


def resolve_image_cond_config(
    config: dict[str, Any],
    download_if_missing: bool,
    hf_endpoint: str = "",
    naf_mode: str = "fallback_if_missing",
    naf_target_size: str = "upstream",
) -> dict[str, Any]:
    resolved = dict(config)
    model_name = resolved.get("model_name", DEFAULT_DINO_REPO) or DEFAULT_DINO_REPO
    resolved["model_name"] = resolve_helper_model_path(
        model_name,
        download_if_missing,
        "DINOv3 image encoder",
        hf_endpoint,
    )
    if resolved.get("use_naf_upsample", False):
        resolved["naf_download_if_missing"] = bool(download_if_missing)
        resolved["naf_fallback_mode"] = "strict" if naf_mode == "strict" else "duplicate_lr"
        if naf_target_size != "upstream":
            resolved["naf_target_size"] = int(naf_target_size)
    return resolved


def build_image_cond_model(
    config: dict[str, Any],
    download_if_missing: bool,
    hf_endpoint: str = "",
    naf_mode: str = "fallback_if_missing",
    naf_target_size: str = "upstream",
    naf_low_vram: bool = False,
    shared_dino_models: dict[str, torch.nn.Module] | None = None,
):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor

    resolved_config = resolve_image_cond_config(config, download_if_missing, hf_endpoint, naf_mode, naf_target_size)
    dino_key = str(resolved_config.get("model_name", DEFAULT_DINO_REPO))
    shared_dino_model = shared_dino_models.get(dino_key) if shared_dino_models is not None else None
    if shared_dino_model is not None:
        resolved_config["shared_dino_model"] = shared_dino_model
    model = DinoV3ProjFeatureExtractor(
        **resolved_config,
        naf_low_vram=bool(naf_low_vram),
    )
    if shared_dino_models is not None and dino_key not in shared_dino_models:
        dino_model = getattr(model, "model", None)
        if isinstance(dino_model, torch.nn.Module):
            shared_dino_models[dino_key] = dino_model
    model.eval()
    return model


def clear_image_conditioning_shared_caches() -> None:
    try:
        from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj

        setattr(image_conditioned_proj, "_SHARED_NAF_MODEL", None)
    except Exception:
        LOGGER.debug("Could not clear Pixal3D shared image-conditioning cache", exc_info=True)
