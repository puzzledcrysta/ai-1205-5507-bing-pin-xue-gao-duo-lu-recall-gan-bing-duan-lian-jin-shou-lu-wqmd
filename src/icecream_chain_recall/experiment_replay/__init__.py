"""M8: Frozen experiment replay, versioned index binding, and store replenishment conclusions."""

from .contracts import (
    CONCLUSION_VERSION_CUTOFF,
    CONCLUSION_VERSION_FULL,
    CONCLUSION_VERSION_PARTIAL,
    ROLLBACK_SCOPE_ALL,
    ROLLBACK_SCOPE_NONE,
    ROLLBACK_SCOPE_PILOT,
    ArmMetrics,
    AttributionRecord,
    ExperimentArmSpec,
    ExperimentSpec,
    IndexBinding,
    IndexSwitchResult,
    IndexVersionRecord,
    IngestionResult,
    LateAttributionShift,
    ReplayPolicy,
    ReplenishmentConclusion,
    StoreReplenishmentAction,
)
from .index_registry import VersionedIndexRegistry
from .service import ExperimentReplayService

__all__ = [
    "CONCLUSION_VERSION_CUTOFF",
    "CONCLUSION_VERSION_PARTIAL",
    "CONCLUSION_VERSION_FULL",
    "ROLLBACK_SCOPE_NONE",
    "ROLLBACK_SCOPE_PILOT",
    "ROLLBACK_SCOPE_ALL",
    "ReplayPolicy",
    "ExperimentSpec",
    "ExperimentArmSpec",
    "AttributionRecord",
    "IngestionResult",
    "ArmMetrics",
    "LateAttributionShift",
    "StoreReplenishmentAction",
    "ReplenishmentConclusion",
    "IndexVersionRecord",
    "IndexSwitchResult",
    "IndexBinding",
    "VersionedIndexRegistry",
    "ExperimentReplayService",
]
