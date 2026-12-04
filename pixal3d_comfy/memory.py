"""VRAM-mode helpers and ComfyUI model-management memory cleanup."""
from __future__ import annotations

import gc
import os

import torch

import comfy.model_management as model_management

from .constants import COMFY_OPS_VRAM_MODES, LOGGER, LOW_VRAM_MODE_CHOICES


def _uses_comfy_ops(vram_mode: str) -> bool:
    return vram_mode in COMFY_OPS_VRAM_MODES


def _uses_low_vram_staging(vram_mode: str) -> bool:
    return vram_mode in LOW_VRAM_MODE_CHOICES


def _uses_comfy_model_management(vram_mode: str) -> bool:
    return vram_mode != "native_low_vram"


def _release_cached_memory(aggressive: bool = False) -> None:
    gc.collect()
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass
    try:
        model_management.soft_empty_cache()
    except Exception:
        pass
    if aggressive and os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetProcessWorkingSetSize(handle, -1, -1)
        except Exception:
            LOGGER.debug("Could not trim Windows process working set", exc_info=True)


def prune_stale_loaded_models() -> None:
    loaded = getattr(model_management, "current_loaded_models", None)
    if loaded is None:
        return
    for loaded_model in list(loaded):
        try:
            patcher = getattr(loaded_model, "model", None)
            real_model = getattr(patcher, "model", None) if patcher is not None else None
            real_ref = getattr(loaded_model, "real_model", None)
            loaded_real_model = real_ref() if callable(real_ref) else None
            model_finalizer = getattr(loaded_model, "model_finalizer", None)
        except Exception:
            patcher = None
            real_model = None
            loaded_real_model = None
            model_finalizer = None
        if patcher is None or real_model is None or loaded_real_model is None or model_finalizer is None:
            for attr in ("model_finalizer", "_patcher_finalizer"):
                finalizer = getattr(loaded_model, attr, None)
                if finalizer is not None:
                    try:
                        finalizer.detach()
                    except Exception:
                        pass
                    try:
                        setattr(loaded_model, attr, None)
                    except Exception:
                        pass
            try:
                loaded.remove(loaded_model)
            except ValueError:
                pass


def release_pixal3d_runtime_memory(aggressive: bool = False) -> None:
    prune_stale_loaded_models()
    _release_cached_memory(aggressive=aggressive)


def remove_loaded_model_entries_for_patcher(patcher) -> bool:
    loaded = getattr(model_management, "current_loaded_models", None)
    if loaded is None:
        return False
    removed = False
    for loaded_model in list(loaded):
        if getattr(loaded_model, "model", None) is patcher:
            try:
                model_unload = getattr(loaded_model, "model_unload", None)
                if callable(model_unload):
                    try:
                        model_unload()
                    except AttributeError as exc:
                        if "NoneType" not in str(exc):
                            raise
                        LOGGER.debug("Ignoring already-detached Pixal3D loaded model entry during offload.")
                elif getattr(patcher, "model", None) is not None:
                    patcher.detach()
            finally:
                try:
                    loaded.remove(loaded_model)
                    removed = True
                except ValueError:
                    pass
    return removed


def estimate_inference_memory_required(pipeline_type: str, max_num_tokens: int) -> int:
    base_gb = 6 if pipeline_type == "1536_cascade" else 4
    token_gb = max(0, int(max_num_tokens) - 49152) / 49152
    return int((base_gb + token_gb * 2) * 1024**3)


def count_comfy_cast_modules(module: torch.nn.Module) -> tuple[int, int]:
    castable = 0
    parameterized = 0
    for child in module.modules():
        if any(True for _ in child.parameters(recurse=False)):
            parameterized += 1
            if hasattr(child, "comfy_cast_weights"):
                castable += 1
    return castable, parameterized
