"""FlashAttention 2/3 backend selection."""
from __future__ import annotations

import os

from .env import _repo_root, _try_import


def resolve_attention_backend(attention_backend: str) -> str:
    if attention_backend == "flash_attn_2":
        ok, detail = _try_import("flash_attn")
        if not ok:
            raise RuntimeError(f"FlashAttention 2 was selected, but flash_attn could not import: {detail}")
        return "flash_attn"
    if attention_backend == "flash_attn_3":
        ok, detail = _try_import("flash_attn_interface")
        if not ok:
            raise RuntimeError(f"FlashAttention 3 was selected, but flash_attn_interface could not import: {detail}")
        return "flash_attn_3"
    if attention_backend != "auto":
        raise ValueError(f"Unsupported attention backend: {attention_backend}")
    fa3_ok, _ = _try_import("flash_attn_interface")
    if fa3_ok:
        return "flash_attn_3"
    fa2_ok, _ = _try_import("flash_attn")
    if fa2_ok:
        return "flash_attn"
    raise RuntimeError("Pixal3D sparse attention needs FlashAttention 2 or 3. Install one wheel in ComfyUI's venv.")


def apply_attention_backend(attention_backend: str) -> str:
    backend = resolve_attention_backend(attention_backend)
    os.environ["ATTN_BACKEND"] = backend
    os.environ["SPARSE_ATTN_BACKEND"] = backend
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("FLEX_GEMM_AUTOTUNER_VERBOSE", "1")
    os.environ.setdefault("FLEX_GEMM_AUTOTUNE_CACHE_PATH", str(_repo_root() / "autotune_cache.json"))

    try:
        from pixal3d.modules.attention import config as dense_config

        dense_config.set_backend(backend)
    except Exception:
        pass
    try:
        from pixal3d.modules.sparse import config as sparse_config

        sparse_config.set_attn_backend(backend)
    except Exception:
        pass
    return backend
