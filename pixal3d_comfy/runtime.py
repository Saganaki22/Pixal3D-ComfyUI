"""Backward-compatible facade for the Pixal3D ComfyUI runtime.

The implementation lives in focused submodules of this package:

- constants: option lists, default repos, image-conditioning configs
- comfy_compat: ComfyUI patches and temporary torch.nn op swapping
- memory: VRAM-mode helpers and model-management cleanup
- model_paths: finding and downloading model files
- env: environment report, source path, CUDA extension aliases
- attention: FlashAttention backend selection
- image_utils: IMAGE tensor <-> PIL conversion and padding
- pipeline_setup: pipeline config, RMBG, image-conditioning models
- camera: MoGe loading and camera estimation
- handle: Comfy wrapper, model handle, result container
- loader: load_pixal3d_model
- inference: run_pixal3d
- glb_export: export_glb

Every name that used to live here is re-exported, so existing imports keep working.
"""
from __future__ import annotations

from .constants import (  # noqa: F401
    LOGGER,
    DEFAULT_MODEL_REPO,
    DEFAULT_DINO_REPO,
    DEFAULT_REMBG_REPO,
    DEFAULT_MOGE_REPO,
    NATIVE_COMFY_MOGE_REPO,
    NATIVE_COMFY_MOGE_SUBDIR,
    NATIVE_COMFY_MOGE_FILES,
    NATIVE_COMFY_MOGE_MODEL,
    ATTENTION_CHOICES,
    VRAM_MODE_CHOICES,
    NAF_MODE_CHOICES,
    NAF_TARGET_SIZE_CHOICES,
    COMFY_OPS_VRAM_MODES,
    LOW_VRAM_MODE_CHOICES,
    REQUIRED_CUDA_MODULE_GROUPS,
    OPTIONAL_CUDA_MODULES,
    IMAGE_COND_CONFIGS,
)
from .comfy_compat import (  # noqa: F401
    _install_safe_model_patcher_del,
    _temporary_comfy_ops,
    _refresh_pixal3d_precision_module_types,
)
from .memory import (  # noqa: F401
    _uses_comfy_ops,
    _uses_low_vram_staging,
    _uses_comfy_model_management,
    _release_cached_memory,
    prune_stale_loaded_models,
    release_pixal3d_runtime_memory,
    remove_loaded_model_entries_for_patcher,
    estimate_inference_memory_required,
    count_comfy_cast_modules,
)
from .model_paths import (  # noqa: F401
    pixal3d_models_dir,
    moge_models_dir,
    _repo_folder_name,
    _repo_basename,
    _repo_cache_folder_name,
    _normalize_hf_repo_id,
    _snapshot_subdirs,
    _candidate_snapshot_dirs,
    _missing_pixal3d_model_files,
    _snapshot_has_files,
    _find_local_model_file,
    _download_snapshot,
    _download_hf_file_to_path,
    _remove_snapshot_metadata,
    resolve_model_path,
    _find_pixal3d_model_dir,
    resolve_helper_model_path,
    resolve_native_comfy_moge_path,
    configure_torch_hub_cache,
)
from .env import (  # noqa: F401
    _repo_root,
    _module_available,
    _try_import,
    _try_import_any,
    _import_first,
    _cuda_capability,
    _is_blackwell_gpu,
    environment_report,
    ensure_pixal3d_source,
    ensure_cuda_aliases,
)
from .attention import (  # noqa: F401
    resolve_attention_backend,
    apply_attention_backend,
)
from .image_utils import (  # noqa: F401
    tensor_to_pil,
    pil_to_tensor,
    _pil_has_useful_alpha,
    _pad_to_square,
)
from .pipeline_setup import (  # noqa: F401
    install_disabled_rembg,
    _rembg_is_disabled,
    _move_rembg_model,
    _cpu_module,
    _offload_low_vram_pipeline_modules,
    prepare_pipeline_config,
    resolve_image_cond_config,
    build_image_cond_model,
    clear_image_conditioning_shared_caches,
)
from .camera import (  # noqa: F401
    _native_comfy_moge_v2_vitl_config,
    load_moge_model,
    compute_f_pixels,
    distance_from_fov,
    estimate_camera_params,
)
from .handle import (  # noqa: F401
    _sanitize_module_name,
    _device_from_to_args,
    _module_unique_tensors,
    _ModuleResidencyVBar,
    Pixal3DTorchWrapper,
    Pixal3DHandle,
    Pixal3DResult,
)
from .loader import (  # noqa: F401
    load_pixal3d_model,
)
from .inference import (  # noqa: F401
    run_pixal3d,
)
from .glb_export import (  # noqa: F401
    export_glb,
)

# Module attributes the old single-file runtime exposed.
import comfy.model_management as model_management  # noqa: E402,F401
import comfy.model_patcher  # noqa: E402,F401
import folder_paths  # noqa: E402,F401
