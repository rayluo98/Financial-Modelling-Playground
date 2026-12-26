"""Unified storage path configuration for the Quant_Trading repository.

Replaces the legacy ``GLOBAL.config`` XML stub with environment-driven paths
and safe local defaults for offline development and unit tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LOCAL_NAS_ROOT = Path("./_nas_local")
DEFAULT_LOCAL_REPLAY_DIR = Path("./_replay_cache")


def _detect_nas_root() -> Path:
    for env_var in ("QUANT_NAS_ROOT", "QUANT_STORAGE_ROOT"):
        env_root = os.environ.get(env_var)
        if env_root:
            return Path(env_root)
    return DEFAULT_LOCAL_NAS_ROOT


@dataclass(frozen=True)
class StorageConfig:
    """Resolved paths for Parquet lake, legacy cache, logs, and local replay."""

    nas_root: Path
    datalake_dir: Path
    legacy_cache_dir: Path
    logs_dir: Path
    derived_dir: Path
    local_replay_dir: Path

    @classmethod
    def from_env(cls) -> "StorageConfig":
        nas_root = _detect_nas_root()
        datalake_dir = Path(os.environ.get("QUANT_DATA_LAKE_DIR") or (nas_root / "datalake"))
        legacy_cache_dir = Path(os.environ.get("QUANT_CACHE_DIR") or (nas_root / "_Cache"))
        logs_dir = Path(os.environ.get("QUANT_LOGS_DIR") or (nas_root / "_Logs"))
        derived_dir = Path(os.environ.get("QUANT_DERIVED_DIR") or (datalake_dir / "derived"))
        local_replay_dir = Path(os.environ.get("QUANT_REPLAY_DIR") or DEFAULT_LOCAL_REPLAY_DIR)
        return cls(
            nas_root=nas_root,
            datalake_dir=datalake_dir,
            legacy_cache_dir=legacy_cache_dir,
            logs_dir=logs_dir,
            derived_dir=derived_dir,
            local_replay_dir=local_replay_dir,
        )


def load_storage_config() -> StorageConfig:
    """Convenience helper returning the environment-resolved :class:`StorageConfig`."""
    return StorageConfig.from_env()


__all__ = [
    "DEFAULT_LOCAL_NAS_ROOT",
    "DEFAULT_LOCAL_REPLAY_DIR",
    "StorageConfig",
    "load_storage_config",
]
