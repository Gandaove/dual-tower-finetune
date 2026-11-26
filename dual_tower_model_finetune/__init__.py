"""Public package entrypoint for dual_tower_model_finetune.

Allows `from dual_tower_model_finetune import ...` without installing
top-level `dataset`, `models`, or `utils` packages into `site-packages` or
modifying internal framework imports.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Tuple

_PKG_NAME = __name__
_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent

_INTERNAL_SUBPKGS = ("dataset", "models", "utils")
_CACHED_INTERNAL_MODULES: Dict[str, object] = {}

_EXPORT_MAP: Dict[str, Tuple[str, str]] = {
    # Config & Taxonomy
    "Config": ("utils.config", "Config"),
    "ModelConfig": ("utils.config", "ModelConfig"),
    "DataConfig": ("utils.config", "DataConfig"),
    "TrainConfig": ("utils.config", "TrainConfig"),
    "TaxonomyClasses": ("utils.config", "TaxonomyClasses"),
    "get_args": ("utils.config", "get_args"),
    # Training & Evaluation
    "Trainer": ("utils.trainer", "Trainer"),
    "Evaluator": ("utils.evaluator", "Evaluator"),
    # Dataset & Augmentation
    "DualTowerTransforms": ("dataset.augment", "DualTowerTransforms"),
    "DualTowerDataset": ("dataset.dataset", "DualTowerDataset"),
    "DualTowerDataModule": ("dataset.dataset", "DualTowerDataModule"),
    "build_dual_tower_datamodule": ("dataset.dataset", "build_dual_tower_datamodule"),
    # Models & LoRA Merger
    "BaseDualTowerModel": ("models.dual_tower_multimodal", "BaseDualTowerModel"),
    "Siglip": ("models.dual_tower_multimodal", "Siglip"),
    "TIPsv2": ("models.dual_tower_multimodal", "TIPsv2"),
    "FGClip": ("models.dual_tower_multimodal", "FGClip"),
    "BioClip2": ("models.dual_tower_multimodal", "BioClip2"),
    "build_model": ("models.dual_tower_multimodal", "build_model"),
    "build_dual_tower_model": ("models.dual_tower_multimodal", "build_dual_tower_model"),
    "MergeConfig": ("models.merger", "MergeConfig"),
    "merge_lora_weights": ("models.merger", "merge_lora_weights"),
    # Root CLI / Runtime Classes (available in editable / repo-root checkouts)
    "StandaloneValidator": ("_root:valid.py", "StandaloneValidator"),
    "ZeroShotImageClassifier": ("_root:infer.py", "ZeroShotImageClassifier"),
    "DualTowerExporter": ("_root:export.py", "DualTowerExporter"),
    "TowerClassifier": ("_root:trt_engine.py", "TowerClassifier"),
    "TRTZeroShotClassifier": ("_root:trt_engine.py", "TRTZeroShotClassifier"),
}

__all__ = list(_EXPORT_MAP.keys())


def _is_internal_name(mod_name: str) -> bool:
    return any(mod_name == sub or mod_name.startswith(f"{sub}.") for sub in _INTERNAL_SUBPKGS)


@contextmanager
def _scoped_repo_imports():
    """Temporarily resolve internal `dataset`/`models`/`utils` imports against `_REPO_ROOT`."""
    if not _REPO_ROOT.is_dir():
        raise ImportError(f"Repository root not found at '{_REPO_ROOT}'. Install in editable mode (`pip install -e .`).")

    repo_str = str(_REPO_ROOT)
    saved_modules: Dict[str, object] = {}
    injected_keys = []

    for k in list(sys.modules.keys()):
        if _is_internal_name(k):
            saved_modules[k] = sys.modules.pop(k)

    for k, mod in _CACHED_INTERNAL_MODULES.items():
        sys.modules[k] = mod
        injected_keys.append(k)

    sys.path.insert(0, repo_str)
    before_keys = set(sys.modules.keys())
    try:
        yield
    finally:
        if repo_str in sys.path:
            sys.path.remove(repo_str)

        after_keys = set(sys.modules.keys())
        for k in after_keys - before_keys:
            if _is_internal_name(k):
                _CACHED_INTERNAL_MODULES[k] = sys.modules[k]
                sys.modules.pop(k, None)

        for k in injected_keys:
            sys.modules.pop(k, None)
        for k, mod in saved_modules.items():
            sys.modules[k] = mod


def _load_root_module(filename: str):
    mod_name = f"{_PKG_NAME}._ext_{Path(filename).stem}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    file_path = _REPO_ROOT / filename
    if not file_path.is_file():
        raise ImportError(
            f"Cannot load '{filename}' from '{_REPO_ROOT}'. "
            "Install in editable mode (`pip install -e .`) or run inside the repository checkout."
        )

    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def __getattr__(name: str):
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    target, attr = _EXPORT_MAP[name]
    with _scoped_repo_imports():
        if target.startswith("_root:"):
            mod = _load_root_module(target[len("_root:") :])
        else:
            mod = importlib.import_module(target)
    obj = getattr(mod, attr)
    globals()[name] = obj
    return obj


def __dir__():
    return sorted(set(globals().keys()) | set(__all__))
