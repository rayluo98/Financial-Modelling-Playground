"""Native C++ extension package for Quant_Trading."""

from __future__ import annotations

try:
    from . import _quant_core

    HAS_NATIVE_CORE = True
    path_signatures = _quant_core.path_signatures
    filtering = _quant_core.filtering
    stats = _quant_core.stats
except ImportError as exc:  # pragma: no cover - triggered only before building
    _quant_core = None
    path_signatures = None
    filtering = None
    stats = None
    HAS_NATIVE_CORE = False
    raise ImportError(
        "Native extension C2Py._quant_core is not built. Build it with:\n"
        "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
    ) from exc

__all__ = ["HAS_NATIVE_CORE", "_quant_core", "filtering", "path_signatures", "stats"]
