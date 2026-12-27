"""TESSERAE-S2S Official Institutional Python Client SDK (MIT License)."""

from .client import TesseraeClient, verify_webhook_signature

__all__ = ["TesseraeClient", "verify_webhook_signature"]
__version__ = "1.1.0"
