"""Comfy model-management wrapper, model handle, and result container."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

import comfy.model_management as model_management
import comfy.model_patcher

from .constants import LOGGER
from .memory import (
    _release_cached_memory,
    _uses_comfy_model_management,
    _uses_low_vram_staging,
    prune_stale_loaded_models,
    release_pixal3d_runtime_memory,
    remove_loaded_model_entries_for_patcher,
)
from .pipeline_setup import _offload_low_vram_pipeline_modules, clear_image_conditioning_shared_caches


def _sanitize_module_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def _device_from_to_args(args, kwargs) -> torch.device | None:
    if "device" in kwargs and kwargs["device"] is not None:
        return torch.device(kwargs["device"])
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg.device
        if isinstance(arg, torch.device):
            return arg
        if isinstance(arg, str):
            return torch.device(arg)
        if isinstance(arg, int):
            return torch.device("cuda", arg)
    return None


def _module_unique_tensors(modules: list[torch.nn.Module]) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    for module in modules:
        for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
            if tensor is None:
                continue
            key = id(tensor)
            if key in seen:
                continue
            seen.add(key)
            tensors.append(tensor)
    return tensors


class _ModuleResidencyVBar:
    page_size = 32 * 1024 * 1024

    def __init__(self, modules: list[torch.nn.Module]):
        self.tensors = _module_unique_tensors(modules)
        self.total_size = sum(tensor.nelement() * tensor.element_size() for tensor in self.tensors)

    @property
    def offset(self) -> int:
        return self.total_size

    def _cuda_size(self) -> int:
        return sum(
            tensor.nelement() * tensor.element_size()
            for tensor in self.tensors
            if tensor.device.type == "cuda"
        )

    def loaded_size(self) -> int:
        return self._cuda_size()

    def get_watermark(self) -> int:
        return self.loaded_size()

    def get_residency(self) -> list[int]:
        cuda = self._cuda_size()
        if self.total_size <= 0:
            return []
        pages = max(1, math.ceil(self.total_size / self.page_size))
        cuda_pages = min(pages, math.ceil(cuda / self.page_size)) if cuda > 0 else 0
        return [1] * cuda_pages + [0] * (pages - cuda_pages)


class Pixal3DTorchWrapper(torch.nn.Module):
    def __init__(self, pipeline, moge_model, vram_mode: str):
        super().__init__()
        self.pipeline = pipeline
        self.vram_mode = vram_mode
        self.active_device = torch.device("cpu")
        self.dynamic_vbars = {}
        self.pipeline_modules = torch.nn.ModuleDict(
            {_sanitize_module_name(name): module for name, module in pipeline.models.items()}
        )
        for attr in (
            "image_cond_model_ss",
            "image_cond_model_shape_512",
            "image_cond_model_shape_1024",
            "image_cond_model_tex_1024",
        ):
            module = getattr(pipeline, attr, None)
            if isinstance(module, torch.nn.Module):
                self.add_module(attr, module)
        if isinstance(getattr(pipeline, "rembg_model", None), torch.nn.Module):
            self.add_module("rembg_model", pipeline.rembg_model)
        if isinstance(moge_model, torch.nn.Module):
            self.moge_model = moge_model
        else:
            self.moge_model = None
        self._install_helper_vbars()

    def _install_helper_vbars(self) -> None:
        rembg = getattr(self, "rembg_model", None)
        if isinstance(rembg, torch.nn.Module):
            self.dynamic_vbars["Pixal3D RMBG helper"] = _ModuleResidencyVBar([rembg])
        if isinstance(self.moge_model, torch.nn.Module):
            self.dynamic_vbars["Pixal3D MoGe helper"] = _ModuleResidencyVBar([self.moge_model])

    def to(self, *args, **kwargs):
        device = _device_from_to_args(args, kwargs)
        if device is not None:
            self.active_device = device
            self.pipeline._device = device
        if _uses_low_vram_staging(self.vram_mode):
            return self
        result = super().to(*args, **kwargs)
        if device is not None:
            self.active_device = device
            self.pipeline._device = device
        return result

    def activate_device(self, device: torch.device) -> None:
        self.active_device = torch.device(device)
        if _uses_low_vram_staging(self.vram_mode):
            _offload_low_vram_pipeline_modules(self.pipeline)
            if self.moge_model is not None:
                self.moge_model.cpu()
            _release_cached_memory()
        self.pipeline._device = self.active_device

    def forward(self, *args, **kwargs):
        raise RuntimeError("Pixal3DTorchWrapper is a Comfy model-management wrapper, not a direct nn.Module.")

    def get_dtype(self):
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return torch.float32

    def release(self) -> None:
        """Break Python references so stale loader settings do not keep RAM alive."""
        pipeline = getattr(self, "pipeline", None)
        try:
            self.cpu()
        except Exception:
            try:
                if pipeline is not None and hasattr(pipeline, "cpu"):
                    pipeline.cpu()
            except Exception:
                LOGGER.debug("Could not move Pixal3D pipeline to CPU before release", exc_info=True)

        if pipeline is not None:
            for attr in (
                "image_cond_model_ss",
                "image_cond_model_shape_512",
                "image_cond_model_shape_1024",
                "image_cond_model_tex_1024",
                "rembg_model",
            ):
                try:
                    setattr(pipeline, attr, None)
                except Exception:
                    pass
            try:
                pipeline.models.clear()
            except Exception:
                pass

        clear_image_conditioning_shared_caches()
        try:
            self.dynamic_vbars.clear()
        except Exception:
            self.dynamic_vbars = {}
        self.pipeline = None
        self.moge_model = None
        self.pipeline_modules = torch.nn.ModuleDict()
        for name in list(self._modules.keys()):
            self._modules.pop(name, None)


@dataclass
class Pixal3DHandle:
    patcher: comfy.model_patcher.CoreModelPatcher
    model_repo: str
    moge_repo: str
    attention_backend: str
    resolved_attention_backend: str
    vram_mode: str
    source_root: Path
    destroyed: bool = False

    def load_for_inference(self, memory_required: int = 0) -> Pixal3DTorchWrapper:
        if self.destroyed:
            raise RuntimeError("This Pixal3D model handle was unloaded. Run the Pixal3D Model Loader again.")
        prune_stale_loaded_models()
        wrapper = self.patcher.model
        if not _uses_comfy_model_management(self.vram_mode):
            device = model_management.get_torch_device()
            if memory_required:
                try:
                    model_management.free_memory(memory_required, device)
                except Exception:
                    LOGGER.debug("Could not pre-free ComfyUI memory for native Pixal3D low-VRAM run", exc_info=True)
            wrapper.activate_device(device)
            return wrapper
        model_management.load_models_gpu(
            [self.patcher],
            memory_required=memory_required,
            force_full_load=(self.vram_mode == "full_gpu"),
        )
        wrapper.activate_device(model_management.get_torch_device())
        return wrapper

    def offload(self) -> None:
        try:
            patcher = getattr(self, "patcher", None)
            if patcher is not None:
                unloaded = remove_loaded_model_entries_for_patcher(patcher)
                if not unloaded:
                    patcher.detach()
        finally:
            release_pixal3d_runtime_memory()

    def destroy(self) -> None:
        if self.destroyed:
            return
        try:
            self.offload()
        finally:
            patcher = getattr(self, "patcher", None)
            wrapper = getattr(patcher, "model", None) if patcher is not None else None
            if isinstance(wrapper, Pixal3DTorchWrapper):
                wrapper.release()
            if patcher is not None:
                try:
                    patcher.cleanup()
                except Exception:
                    pass
            self.destroyed = True
            release_pixal3d_runtime_memory(aggressive=True)


@dataclass
class Pixal3DResult:
    mesh: Any
    shape_slat: Any
    tex_slat: Any
    resolution: int
    attr_layout: dict[str, slice]
    camera_params: dict[str, float]
    rembg_image: Image.Image | None = None
    rembg_used: bool = False
