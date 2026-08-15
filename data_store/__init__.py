"""Unified clip storage layer.

Every clip in the system -- live captures, guided recordings, and imported
contributor packs -- lives in one SQLite table behind
:class:`data_store.repository.ClipRepository`. Nothing else in the codebase
should open the database directly.
"""

from data_store.schema import (
    CANDIDATE_TYPES,
    LABELS,
    LABEL_TO_TARGET,
    SCHEMA_VERSION,
    TAGS,
    connect,
    ensure_schema,
)
from data_store.repository import ClipRepository

__all__ = [
    "CANDIDATE_TYPES",
    "ClipRepository",
    "LABELS",
    "LABEL_TO_TARGET",
    "SCHEMA_VERSION",
    "TAGS",
    "connect",
    "ensure_schema",
]
