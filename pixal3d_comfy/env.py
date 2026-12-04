"""Environment probing, source path setup, and CUDA extension aliases."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import torch

from .constants import LOGGER, OPTIONAL_CUDA_MODULES, REQUIRED_CUDA_MODULE_GROUPS
from .model_paths import moge_models_dir, pixal3d_models_dir


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _try_import(name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "")
        return True, str(version) if version else "import ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _try_import_any(names: tuple[str, ...]) -> tuple[bool, str, str | None]:
    details = []
    for name in names:
        ok, detail = _try_import(name)
        details.append(f"{name}: {detail}")
        if ok:
            return True, detail, name
    return False, "; ".join(details), None


def _import_first(names: tuple[str, ...]):
    last_exc: Exception | None = None
    for name in names:
        try:
            return importlib.import_module(name), name
        except Exception as exc:
            last_exc = exc
    raise ImportError(f"Could not import any of {names}: {last_exc}")


def _cuda_capability() -> tuple[int, int] | None:
    try:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return int(major), int(minor)
    except Exception:
        pass
    return None


def _is_blackwell_gpu() -> bool:
    capability = _cuda_capability()
    return capability is not None and capability[0] >= 12


def environment_report() -> str:
    lines = ["Pixal3D-ComfyUI environment check", ""]
    lines.append(f"ComfyUI models/Pixal3D: {pixal3d_models_dir()}")
    lines.append(f"ComfyUI models/geometry_estimation: {moge_models_dir()}")
    lines.append(f"Nodepack path: {_repo_root()}")
    lines.append("")

    try:
        import torch

        lines.append(f"Python: {sys.version.split()[0]}")
        lines.append(f"PyTorch: {getattr(torch, '__version__', 'unknown')}")
        lines.append(f"torch.version.cuda: {getattr(torch.version, 'cuda', None)}")
        lines.append(f"torch.cuda.is_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
            capability = _cuda_capability()
            if capability is not None:
                lines.append(f"CUDA capability: {capability[0]}.{capability[1]}")
                lines.append(f"Blackwell/sm_120 class: {_is_blackwell_gpu()}")
    except Exception as exc:
        lines.append(f"Torch check failed: {type(exc).__name__}: {exc}")

    lines.append("")
    lines.append("Required CUDA/Pixal3D modules:")
    required_ok = True
    for label, names in REQUIRED_CUDA_MODULE_GROUPS:
        ok, detail, imported_name = _try_import_any(names)
        required_ok = required_ok and ok
        if ok:
            lines.append(f"- {label}: OK via {imported_name} ({detail})")
        else:
            lines.append(f"- {label}: MISSING ({detail})")

    lines.append("")
    lines.append("Attention modules, need at least one:")
    fa2_ok, fa2_detail = _try_import("flash_attn")
    fa3_ok, fa3_detail = _try_import("flash_attn_interface")
    lines.append(f"- flash_attn: {'OK' if fa2_ok else 'MISSING'} ({fa2_detail})")
    lines.append(f"- flash_attn_interface: {'OK' if fa3_ok else 'MISSING'} ({fa3_detail})")
    attention_ok = fa2_ok or fa3_ok

    lines.append("")
    lines.append("Optional modules:")
    for name in OPTIONAL_CUDA_MODULES:
        ok, detail = _try_import(name)
        lines.append(f"- {name}: {'OK' if ok else 'not found'} ({detail})")

    lines.append("")
    lines.append("NAF / NATTEN:")
    natten_ok, natten_detail = _try_import("natten")
    lines.append(f"- natten: {'OK' if natten_ok else 'MISSING'} ({natten_detail})")
    if natten_ok:
        try:
            import natten

            lines.append(f"- natten.HAS_LIBNATTEN: {getattr(natten, 'HAS_LIBNATTEN', 'unknown')}")
        except Exception as exc:
            lines.append(f"- natten.HAS_LIBNATTEN: check failed ({type(exc).__name__}: {exc})")
    else:
        lines.append("- strict NAF mode: unavailable until a CUDA-enabled NATTEN build imports")

    lines.append("")
    if fa3_ok:
        lines.append("Attention auto mode would use: flash_attn_3")
    elif fa2_ok:
        lines.append("Attention auto mode would use: flash_attn_2")
    else:
        lines.append("Attention auto mode would fail: install FlashAttention 2 or 3.")

    if required_ok and attention_ok:
        lines.append("Result: required imports passed. Pixal3D can try to load the model.")
    else:
        lines.append("Result: required imports missing or failed. Install matching wheels for this Python/Torch/CUDA stack.")
    return "\n".join(lines)


def ensure_pixal3d_source(pixal3d_repo_path: str | None = None) -> Path:
    root = _repo_root()
    source_root = root
    if pixal3d_repo_path:
        candidate = Path(pixal3d_repo_path).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"Pixal3D source path does not exist: {candidate}")
        if (candidate / "pixal3d").is_dir():
            source_root = candidate
        elif candidate.name == "pixal3d" and candidate.is_dir():
            source_root = candidate.parent
        else:
            raise FileNotFoundError(f"Pixal3D source path must contain a pixal3d package: {candidate}")

    source_root_str = str(source_root)
    if source_root_str not in sys.path:
        sys.path.insert(0, source_root_str)
    return source_root


def ensure_cuda_aliases() -> None:
    try:
        cumesh_impl, cumesh_name = _import_first(("cumesh_vb", "cumesh"))
        sys.modules.setdefault("cumesh", cumesh_impl)
        sys.modules.setdefault("cumesh.bvh", importlib.import_module(f"{cumesh_name}.bvh"))
    except Exception as exc:
        LOGGER.debug("cumesh alias unavailable yet: %s", exc)

    try:
        flex_impl, flex_name = _import_first(("flex_gemm_ap", "flex_gemm"))
        sys.modules.setdefault("flex_gemm", flex_impl)
        for name in ("ops", "ops.grid_sample", "ops.spconv", "utils", "kernels"):
            sys.modules.setdefault(f"flex_gemm.{name}", importlib.import_module(f"{flex_name}.{name}"))
    except Exception as exc:
        LOGGER.debug("flex_gemm alias unavailable yet: %s", exc)

    try:
        o_voxel_impl, o_voxel_name = _import_first(("o_voxel_vb_ap", "o_voxel"))
        sys.modules.setdefault("o_voxel", o_voxel_impl)
        for name in ("convert", "io", "serialize"):
            sys.modules.setdefault(f"o_voxel.{name}", importlib.import_module(f"{o_voxel_name}.{name}"))
        postprocess = importlib.import_module("pixal3d_comfy.postprocess")
        sys.modules["o_voxel.postprocess"] = postprocess
        setattr(sys.modules["o_voxel"], "postprocess", postprocess)
    except Exception as exc:
        LOGGER.debug("o_voxel alias unavailable yet: %s", exc)
