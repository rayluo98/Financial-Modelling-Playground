"""Backward-compatibility shim for ``ReferentialData.polygonData``.

Polygon.io rebranded to Massive.com (Oct 30, 2025). All active implementation
now lives in :mod:`ReferentialData.massiveData`. Prefer importing
``MassiveAPI`` directly for new code.
"""

import logging

from ReferentialData.massiveData import (
    MASSIVE_BASE_URL,
    MassiveAPI,
    MassiveEntitlementError,
    adjust_histo_to_splits,
    applySplitPricing,
)

logger = logging.getLogger(__name__)


class PolygonAPI(MassiveAPI):
    """Deprecated alias for :class:`ReferentialData.massiveData.MassiveAPI`."""

    def __init__(self, *args, **kwargs) -> None:
        logger.debug("PolygonAPI is deprecated; use ReferentialData.massiveData.MassiveAPI instead.")
        super().__init__(*args, **kwargs)


__all__ = [
    "MASSIVE_BASE_URL",
    "MassiveAPI",
    "MassiveEntitlementError",
    "PolygonAPI",
    "adjust_histo_to_splits",
    "applySplitPricing",
]
