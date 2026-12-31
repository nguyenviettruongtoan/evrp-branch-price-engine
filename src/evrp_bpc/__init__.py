"""evrp_bpc: Exact C++17 Branch-and-Price for E-VRPTW with CC-CV Charging & Conformal Control."""

from __future__ import annotations

try:
    from . import _espprc_core  # type: ignore[attr-defined]
    CPP_AVAILABLE = True
except ImportError:
    _espprc_core = None  # type: ignore[assignment]
    CPP_AVAILABLE = False

__all__ = ["CPP_AVAILABLE", "_espprc_core"]
__version__ = "1.0.0"
