"""REST blueprints backing the web interface.

Each module owns one screen's worth of endpoints and is mounted under
``/api/<name>``.

Blueprints are imported lazily, on purpose. Several of them pull in PyTorch and
ONNX Runtime; the collector app a contributor runs has neither, and it imports
``dashboard.api.record`` for the prompt endpoints. Importing everything here
would make the collector require the whole training stack.
"""

from __future__ import annotations

BLUEPRINT_MODULES = (
    "live",
    "data",
    "record",
    "sessions",
    "train",
    "models",
    "share",
    "settings",
)


def all_blueprints() -> list:
    """Import and return every blueprint. Called once by the app factory."""
    from importlib import import_module

    blueprints = []
    for name in BLUEPRINT_MODULES:
        module = import_module(f"dashboard.api.{name}")
        blueprints.append(module.bp)
    return blueprints


def __getattr__(name: str):
    # Kept so `from dashboard.api import ALL_BLUEPRINTS` still works.
    if name == "ALL_BLUEPRINTS":
        return all_blueprints()
    raise AttributeError(name)


__all__ = ["BLUEPRINT_MODULES", "all_blueprints"]
