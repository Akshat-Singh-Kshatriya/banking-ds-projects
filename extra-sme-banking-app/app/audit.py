"""Tamper-evident audit trail (hash chain, like a mini blockchain without the hype)."""
import hashlib
import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import AuditLog

GENESIS = "0" * 64


def _digest(prev_hash: str, ts: str, actor: str, action: str, entity: str, entity_id: str, details: str) -> str:
    payload = json.dumps([prev_hash, ts, actor, action, entity, entity_id, details], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def record(db: Session, actor: str, action: str, entity: str, entity_id, details: dict | None = None) -> None:
    last = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(1)).first()
    prev = last.hash if last else GENESIS
    ts = datetime.now(timezone.utc).isoformat()
    det = json.dumps(details or {}, sort_keys=True, default=str)
    eid = str(entity_id)
    db.add(AuditLog(ts=ts, actor=actor, action=action, entity=entity, entity_id=eid, details=det,
                    prev_hash=prev, hash=_digest(prev, ts, actor, action, entity, eid, det)))
    db.flush()


def verify(db: Session) -> dict:
    prev = GENESIS
    count = 0
    for row in db.scalars(select(AuditLog).order_by(AuditLog.id)):
        expected = _digest(prev, row.ts, row.actor, row.action, row.entity, row.entity_id, row.details)
        if row.prev_hash != prev or row.hash != expected:
            return {"valid": False, "entries_checked": count, "broken_at_id": row.id}
        prev = row.hash
        count += 1
    return {"valid": True, "entries_checked": count, "broken_at_id": None}
