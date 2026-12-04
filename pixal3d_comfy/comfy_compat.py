"""ComfyUI compatibility patches and temporary torch.nn op swapping."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch

import comfy.model_patcher


def _install_safe_model_patcher_del() -> None:
    """Avoid noisy ignored exceptions from already-detached Comfy patchers."""
    model_patcher_cls = getattr(comfy.model_patcher, "ModelPatcher", None)
    if model_patcher_cls is None or getattr(model_patcher_cls, "_pixal3d_safe_del", False):
        return

    original_del = getattr(model_patcher_cls, "__del__", None)
    if not callable(original_del):
        return

    def safe_del(self):
        if getattr(self, "model", None) is None:
            return
        try:
            return original_del(self)
        except AttributeError as exc:
            if "NoneType" not in str(exc):
                raise

    model_patcher_cls.__del__ = safe_del
    model_patcher_cls._pixal3d_safe_del = True
    model_patcher_cls._pixal3d_original_del = original_del


_install_safe_model_patcher_del()


@contextmanager
def _temporary_comfy_ops(enabled: bool):
    import comfy.memory_management

    originals = {}
    original_aimdo_enabled = getattr(comfy.memory_management, "aimdo_enabled", None)

    if enabled:
        import comfy.ops

        ops = comfy.ops.manual_cast
        replacements = {
            "Linear": getattr(ops, "Linear", torch.nn.Linear),
            "Conv1d": getattr(ops, "Conv1d", torch.nn.Conv1d),
            "Conv2d": getattr(ops, "Conv2d", torch.nn.Conv2d),
            "Conv3d": getattr(ops, "Conv3d", torch.nn.Conv3d),
            "BatchNorm2d": getattr(ops, "BatchNorm2d", torch.nn.BatchNorm2d),
            "GroupNorm": getattr(ops, "GroupNorm", torch.nn.GroupNorm),
            "LayerNorm": getattr(ops, "LayerNorm", torch.nn.LayerNorm),
            "ConvTranspose1d": getattr(ops, "ConvTranspose1d", torch.nn.ConvTranspose1d),
            "ConvTranspose2d": getattr(ops, "ConvTranspose2d", torch.nn.ConvTranspose2d),
            "Embedding": getattr(ops, "Embedding", torch.nn.Embedding),
        }
        for name, replacement in replacements.items():
            if hasattr(torch.nn, name):
                originals[name] = getattr(torch.nn, name)
                setattr(torch.nn, name, replacement)

    # Pixal3D constructors inspect parameters before load_state_dict runs.
    # Comfy's Windows lazy init can temporarily create no-parameter layers,
    # which breaks those constructors. Suppress that lazy init for every
    # Pixal3D load mode because previously imported Pixal3D classes may still
    # inherit Comfy's patched torch.nn bases after switching modes.
    if original_aimdo_enabled is not None:
        comfy.memory_management.aimdo_enabled = False

    try:
        _refresh_pixal3d_precision_module_types()
        yield
    finally:
        if original_aimdo_enabled is not None:
            comfy.memory_management.aimdo_enabled = original_aimdo_enabled
        for name, original in originals.items():
            setattr(torch.nn, name, original)
        _refresh_pixal3d_precision_module_types()


def _refresh_pixal3d_precision_module_types() -> None:
    try:
        from torch.nn.modules.conv import Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, ConvTranspose3d
        from torch.nn.modules.linear import Linear
        from pixal3d.modules import sparse as sparse_modules
        from pixal3d.modules import utils as pixal3d_utils
    except Exception:
        return

    module_types: list[type] = []

    def add(module_type: Any) -> None:
        if isinstance(module_type, type) and module_type not in module_types:
            module_types.append(module_type)

    for module_type in (
        Linear,
        Conv1d,
        Conv2d,
        Conv3d,
        ConvTranspose1d,
        ConvTranspose2d,
        ConvTranspose3d,
    ):
        add(module_type)
    for name in (
        "Linear",
        "Conv1d",
        "Conv2d",
        "Conv3d",
        "ConvTranspose1d",
        "ConvTranspose2d",
        "ConvTranspose3d",
    ):
        add(getattr(torch.nn, name, None))
    for name in ("SparseConv3d", "SparseInverseConv3d", "SparseLinear"):
        add(getattr(sparse_modules, name, None))
    try:
        import comfy.ops

        manual_cast_ops = comfy.ops.manual_cast
        for name in (
            "Linear",
            "Conv1d",
            "Conv2d",
            "Conv3d",
            "ConvTranspose1d",
            "ConvTranspose2d",
        ):
            add(getattr(manual_cast_ops, name, None))
    except Exception:
        pass

    pixal3d_utils.MIX_PRECISION_MODULES = tuple(module_types)
