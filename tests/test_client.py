"""Standalone unit tests for the public MIT `tesserae-s2s` client SDK."""

from __future__ import annotations

import hashlib
import hmac

from tesserae_s2s import verify_webhook_signature


def test_verify_webhook_signature_roundtrip():
    payload = b'{"event":"forecast.run.available","model_release":"TesseraeV3.6"}'
    secret = "whsec_public_sdk_test_key"
    valid_sig = "sha256=" + hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    assert verify_webhook_signature(payload, valid_sig, secret) is True
    assert verify_webhook_signature(payload, "sha256=invalid", secret) is False
    assert verify_webhook_signature(payload, "", secret) is False
