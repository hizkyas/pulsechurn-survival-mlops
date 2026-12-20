"""HMAC-SHA256 signed webhook alerts for KS data drift & Critical-ARR churn spikes."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import WebhookEndpoint

logger = logging.getLogger(__name__)


def sign_payload(secret: str, raw: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()


def dispatch_churn_alert(db: Session, event_type: str, data: dict[str, Any]) -> int:
    targets = list(db.scalars(select(WebhookEndpoint).where(WebhookEndpoint.is_active.is_(True))).all())
    if not targets:
        return 0
    raw = json.dumps({"event": event_type, "timestamp": datetime.now(timezone.utc).isoformat(), "data": data}).encode("utf-8")
    sent = 0
    for t in targets:
        try:
            resp = httpx.post(
                t.url,
                content=raw,
                headers={"Content-Type": "application/json", "X-PulseChurn-Signature": sign_payload(t.secret, raw)},
                timeout=3.0,
            )
            if 200 <= resp.status_code < 300:
                sent += 1
        except Exception as exc:
            logger.warning("Webhook %s failed: %s", t.url, exc)
    return sent
