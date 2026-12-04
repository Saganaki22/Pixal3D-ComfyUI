"""Locating and downloading Pixal3D, helper, and MoGe model files."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import torch

import folder_paths

from .constants import (
    DEFAULT_MODEL_REPO,
    LOGGER,
    NATIVE_COMFY_MOGE_FILES,
    NATIVE_COMFY_MOGE_MODEL,
    NATIVE_COMFY_MOGE_REPO,
    NATIVE_COMFY_MOGE_SUBDIR,
)


def pixal3d_models_dir() -> Path:
    models_dir = Path(folder_paths.models_dir) / "Pixal3D"
    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        folder_paths.add_model_folder_path("Pixal3D", str(models_dir))
    except Exception:
        pass
    return models_dir


def moge_models_dir() -> Path:
    models_dir = Path(folder_paths.models_dir) / NATIVE_COMFY_MOGE_SUBDIR
    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        folder_paths.add_model_folder_path("moge", str(models_dir))
    except Exception:
        pass
    return models_dir


def _repo_folder_name(model_repo: str) -> str:
    repo = model_repo.strip().strip("/")
    if not repo:
        return "TencentARC_Pixal3D"
    if re.match(r"^[a-zA-Z]:\\", repo) or repo.startswith(("/", "\\")):
        return Path(repo).name
    return re.sub(r"[^0-9a-zA-Z_.-]+", "_", repo)


def _repo_basename(model_repo: str) -> str:
    repo = model_repo.strip().strip("/")
    if not repo:
        return _repo_folder_name(model_repo)
    return repo.replace("\\", "/").split("/")[-1]


def _repo_cache_folder_name(model_repo: str) -> str:
    repo = model_repo.strip().strip("/").replace("\\", "/")
    parts = [part for part in repo.split("/") if part]
    if len(parts) >= 2:
        return "models--" + "--".join(parts[-2:])
    return "models--" + _repo_folder_name(model_repo)


def _normalize_hf_repo_id(repo_id: str) -> str:
    repo_id = repo_id.strip().strip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if repo_id.startswith(prefix):
            repo_id = repo_id[len(prefix) :]
            break
    return repo_id.strip("/") or NATIVE_COMFY_MOGE_REPO


def _snapshot_subdirs(cache_dir: Path) -> list[Path]:
    snapshots = cache_dir / "snapshots"
    if not snapshots.exists() or not snapshots.is_dir():
        return []
    return sorted(
        [path for path in snapshots.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _candidate_snapshot_dirs(repo_id: str) -> list[Path]:
    root = pixal3d_models_dir()
    candidates: list[Path] = []
    for name in dict.fromkeys(
        [
            _repo_folder_name(repo_id),
            _repo_basename(repo_id),
            _repo_cache_folder_name(repo_id),
        ]
    ):
        candidate = root / name
        candidates.append(candidate)
        candidates.extend(_snapshot_subdirs(candidate))
    return candidates


def _missing_pixal3d_model_files(model_dir: Path) -> list[Path]:
    pipeline_file = model_dir / "pipeline.json"
    if not pipeline_file.exists():
        return [pipeline_file]
    try:
        data = json.loads(pipeline_file.read_text(encoding="utf-8"))
    except Exception:
        return [pipeline_file]
    missing: list[Path] = []
    models = data.get("args", {}).get("models", {})
    for rel_path in models.values():
        base = model_dir / rel_path
        for suffix in (".json", ".safetensors"):
            candidate = Path(str(base) + suffix)
            if not candidate.exists():
                missing.append(candidate)
    return missing


def _snapshot_has_files(model_dir: Path) -> bool:
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    seen_dirs: set[str] = set()
    for current, dirnames, filenames in os.walk(model_dir, followlinks=True):
        current_path = Path(current)
        real_current = os.path.realpath(current)
        if real_current in seen_dirs:
            dirnames[:] = []
            continue
        seen_dirs.add(real_current)
        if ".cache" in current_path.parts or ".git" in current_path.parts:
            dirnames[:] = []
            continue
        dirnames[:] = [name for name in dirnames if name not in {".cache", ".git"}]
        if filenames:
            return True
    return False


def _find_local_model_file(model_dir: Path, names: tuple[str, ...]) -> Path | None:
    if model_dir.is_file():
        return model_dir
    for name in names:
        candidate = model_dir / name
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _download_snapshot(repo_id: str, target: Path, hf_endpoint: str | None = None) -> None:
    from huggingface_hub import snapshot_download

    endpoint = hf_endpoint.strip() if hf_endpoint else None
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        resume_download=True,
        endpoint=endpoint,
    )
    _remove_snapshot_metadata(target)


def _download_hf_file_to_path(repo_id: str, remote_filename: str, destination: Path, hf_endpoint: str | None = None) -> None:
    from huggingface_hub import hf_hub_download

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=".hf_download_", dir=str(destination.parent)))
    try:
        endpoint = hf_endpoint.strip() if hf_endpoint else "https://huggingface.co"
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_filename,
                repo_type="model",
                local_dir=str(temp_root),
                local_dir_use_symlinks=False,
                resume_download=True,
                endpoint=endpoint,
            )
        )
        shutil.move(str(downloaded), str(destination))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _remove_snapshot_metadata(target: Path) -> None:
    target = target.resolve()
    root = pixal3d_models_dir().resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return
    for name in (".cache", ".git"):
        metadata_dir = target / name
        if metadata_dir.exists() and metadata_dir.is_dir():
            shutil.rmtree(metadata_dir, ignore_errors=True)


def resolve_model_path(model_repo: str, download_if_missing: bool, hf_endpoint: str = "") -> str:
    model_repo = model_repo.strip() or DEFAULT_MODEL_REPO
    local_candidate = Path(model_repo).expanduser()
    if local_candidate.exists():
        missing = _missing_pixal3d_model_files(local_candidate)
        if missing:
            preview = "\n".join(str(path) for path in missing[:8])
            raise FileNotFoundError(f"Local Pixal3D model folder is incomplete:\n{preview}")
        return str(local_candidate)

    models_root = pixal3d_models_dir()
    target = models_root / _repo_folder_name(model_repo)
    found_model_dir = _find_pixal3d_model_dir(model_repo)
    if found_model_dir is not None:
        return str(found_model_dir)
    missing = _missing_pixal3d_model_files(target)

    if not download_if_missing:
        raise FileNotFoundError(
            "Pixal3D model is missing. Enable download_if_missing on the loader to download it to "
            f"{target}, or place a complete model snapshot there. Missing files include:\n"
            + "\n".join(str(path) for path in missing[:8])
        )

    LOGGER.info("Downloading Pixal3D model %s to %s", model_repo, target)
    _download_snapshot(model_repo, target, hf_endpoint)
    return str(target)


def _find_pixal3d_model_dir(model_repo: str) -> Path | None:
    for candidate in _candidate_snapshot_dirs(model_repo):
        if candidate.exists() and not _missing_pixal3d_model_files(candidate):
            return candidate
    return None


def resolve_helper_model_path(
    repo_id: str,
    download_if_missing: bool,
    label: str,
    hf_endpoint: str = "",
    preferred_files: tuple[str, ...] = (),
) -> str:
    repo_id = repo_id.strip()
    local_candidate = Path(repo_id).expanduser()
    if local_candidate.exists():
        local_file = _find_local_model_file(local_candidate, preferred_files)
        if local_file is not None:
            return str(local_file)
        return str(local_candidate)

    target = pixal3d_models_dir() / _repo_folder_name(repo_id)
    for candidate in _candidate_snapshot_dirs(repo_id):
        if not _snapshot_has_files(candidate):
            continue
        local_file = _find_local_model_file(candidate, preferred_files)
        if local_file is not None:
            return str(local_file)
        return str(candidate)

    if not download_if_missing:
        raise FileNotFoundError(
            f"{label} helper model is missing at {target}.\n"
            "download_if_missing is false, so Pixal3D-ComfyUI will not download it.\n"
            f"Enable download_if_missing once, or place a complete snapshot of {repo_id} there."
        )

    LOGGER.info("Downloading Pixal3D helper model %s to %s", repo_id, target)
    _download_snapshot(repo_id, target, hf_endpoint)
    local_file = _find_local_model_file(target, preferred_files)
    return str(local_file or target)


def resolve_native_comfy_moge_path(
    repo_id: str,
    download_if_missing: bool,
    hf_endpoint: str = "",
) -> str:
    repo_id = _normalize_hf_repo_id(repo_id or NATIVE_COMFY_MOGE_REPO)
    if repo_id != NATIVE_COMFY_MOGE_REPO:
        LOGGER.warning(
            "Ignoring moge_repo=%s. Pixal3D-ComfyUI uses native ComfyUI MoGe from %s under %s.",
            repo_id,
            NATIVE_COMFY_MOGE_REPO,
            moge_models_dir(),
        )
        repo_id = NATIVE_COMFY_MOGE_REPO

    target_dir = moge_models_dir()
    legacy_dir = Path(folder_paths.models_dir) / "moge"

    if download_if_missing:
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename, remote_filename in NATIVE_COMFY_MOGE_FILES.items():
            destination = target_dir / filename
            if not destination.exists():
                LOGGER.info("Downloading native ComfyUI MoGe file %s from %s to %s", remote_filename, repo_id, destination)
                _download_hf_file_to_path(repo_id, remote_filename, destination, hf_endpoint)

    for search_dir in (target_dir, legacy_dir):
        required_path = search_dir / NATIVE_COMFY_MOGE_MODEL
        if required_path.exists() and required_path.is_file():
            return str(required_path)

    expected = "\n".join(str(target_dir / filename) for filename in NATIVE_COMFY_MOGE_FILES)
    raise FileNotFoundError(
        "Native ComfyUI MoGe is missing.\n"
        f"Download link: https://huggingface.co/{NATIVE_COMFY_MOGE_REPO}\n"
        f"Place the files in ComfyUI/models/{NATIVE_COMFY_MOGE_SUBDIR}/, not in a Hugging Face snapshot folder:\n"
        f"{expected}\n"
        "Enable download_if_missing once to download these files automatically."
    )


def configure_torch_hub_cache() -> None:
    hub_dir = pixal3d_models_dir() / "torch_hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(hub_dir))
    try:
        torch.hub.set_dir(str(hub_dir / "hub"))
    except Exception:
        LOGGER.debug("Could not set torch hub dir", exc_info=True)
