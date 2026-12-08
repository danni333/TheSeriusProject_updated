"""Serius Python SDK: native C-API bindings and OpenAI-compatible HTTP client."""

from .client import SeriusClient, SeriusHTTPError
from .native import SeriusContext, SeriusError, SeriusModel, native_version

__version__ = "0.1.0"

__all__ = [
    "SeriusClient",
    "SeriusContext",
    "SeriusError",
    "SeriusHTTPError",
    "SeriusModel",
    "__version__",
    "native_version",
]
