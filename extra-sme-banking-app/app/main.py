"""SME Banking API - maker-checker payments, bulk uploads, GST invoices, cash-flow forecast."""
import csv
import io
import uuid
from contextlib import asynccontextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import audit, services
from .auth import create_token, get_current_user, login_guard, require_role, verify_password
from .db import Base, SessionLocal, engine, get_db
from .models import (Account, AuditLog, Beneficiary, Invoice, InvoiceStatus, Payment, PaymentStatus,
                     Role, User)
from .schemas import BeneficiaryCreate, InvoiceCreate, PaymentCreate, RejectBody, to_inr
from .seed import seed_if_empty

STATIC = Path(__file__).resolve().parent.parent / "static"
DB = Annotated[Session, Depends(get_db)]
AnyUser = Annotated[User, Depends(get_current_user)]
Maker = Annotated[User, Depends(require_role(Role.MAKER))]
Checker = Annotated[User, Depends(require_role(Role.CHECKER))]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed_if_empty(db)
    yield


app = FastAPI(title="SME Banking API", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


# ---------------- auth ----------------

@app.post("/api/auth/login", tags=["auth"])
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB):
    if login_guard.is_locked(form.username):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed attempts. Try again in 5 minutes.")
    user = db.scalar(select(User).where(User.username == form.username))
    if not user or not verify_password(form.password, user.password_hash):
        login_guard.fail(form.username)
        audit.record(db, form.username, "LOGIN_FAILED", "user", form.username)
        db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
    login_guard.reset(form.username)
    audit.record(db, user.username, "LOGIN", "user", user.username)
    db.commit()
    return {"access_token": create_token(user), "token_type": "bearer", "role": user.role.value}


@app.get("/api/me", tags=["auth"])
def me(user: AnyUser):
    return {"username": user.username, "full_name": user.full_name, "role": user.role.value}


# ---------------- accounts & beneficiaries ----------------

@app.get("/api/accounts", tags=["accounts"])
def list_accounts(_: AnyUser, db: DB):
    return [{"id": a.id, "name": a.name, "account_no": a.account_no, "balance": to_inr(a.balance_paise)}
            for a in db.scalars(select(Account).order_by(Account.id))]


@app.get("/api/beneficiaries", tags=["accounts"])
def list_beneficiaries(_: AnyUser, db: DB):
    return [{"id": b.id, "name": b.name, "account_no": b.account_no, "ifsc": b.ifsc}
            for b in db.scalars(select(Beneficiary).order_by(Beneficiary.id))]


@app.post("/api/beneficiaries", status_code=201, tags=["accounts"])
def add_beneficiary(body: BeneficiaryCreate, user: Annotated[User, Depends(require_role(Role.MAKER, Role.ADMIN))], db: DB):
    b = Beneficiary(name=body.name, account_no=body.account_no, ifsc=body.ifsc, created_by=user.id)
    db.add(b)
    db.flush()
    audit.record(db, user.username, "BENEFICIARY_ADDED", "beneficiary", b.id, body.model_dump())
    db.commit()
    return {"id": b.id, "name": b.name, "account_no": b.account_no, "ifsc": b.ifsc}


# ---------------- payments ----------------

@app.post("/api/payments", status_code=201, tags=["payments"])
def create_payment(body: PaymentCreate, response: Response, user: Maker, db: DB,
                   idempotency_key: Annotated[str, Header(min_length=8, max_length=64)]):
    """Create a payment awaiting approval. `Idempotency-Key` is mandatory: retrying
    with the same key returns the original payment instead of creating a duplicate."""
    fp = services.request_fingerprint(body)

    def replay(existing: Payment):
        if existing.request_hash != fp or existing.maker_id != user.id:
            raise HTTPException(status.HTTP_409_CONFLICT, "Idempotency-Key reused with a different request")
        response.status_code = status.HTTP_200_OK
        response.headers["Idempotent-Replay"] = "true"
        return services.payment_out(existing)

    existing = db.scalar(select(Payment).where(Payment.idempotency_key == idempotency_key))
    if existing:
        return replay(existing)
    try:
        p = services.create_payment(db, user, body, idempotency_key=idempotency_key)
        db.commit()
    except IntegrityError:  # a concurrent request with the same key won the race
        db.rollback()
        return replay(db.scalar(select(Payment).where(Payment.idempotency_key == idempotency_key)))
    return services.payment_out(p)


@app.post("/api/payments/bulk", status_code=201, tags=["payments"])
async def bulk_upload(user: Maker, db: DB, file: UploadFile = File(...)):
    """CSV columns: account_id, beneficiary_id, amount, purpose. All-or-nothing:
    if any row is invalid nothing is created and every bad row is reported."""
    raw = await file.read()
    if len(raw) > 1_000_000:
        raise HTTPException(413, "File too large (max 1 MB)")
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    except UnicodeDecodeError:
        raise HTTPException(422, "File must be UTF-8 CSV")
    required = {"account_id", "beneficiary_id", "amount", "purpose"}
    if not rows or not required.issubset(rows[0].keys()):
        raise HTTPException(422, f"CSV must have header: {', '.join(sorted(required))}")
    if len(rows) > 500:
        raise HTTPException(422, "Max 500 rows per batch")

    valid_accounts = set(db.scalars(select(Account.id)))
    valid_bens = set(db.scalars(select(Beneficiary.id)))
    bodies, errors = [], []
    for n, row in enumerate(rows, start=2):  # row 1 is the header
        try:
            body = PaymentCreate(account_id=int(row["account_id"]), beneficiary_id=int(row["beneficiary_id"]),
                                 amount=Decimal(row["amount"].replace(",", "")), purpose=row["purpose"])
        except (ValueError, InvalidOperation, ValidationError) as e:
            errors.append({"row": n, "error": str(e).splitlines()[0]})
            continue
        if body.account_id not in valid_accounts:
            errors.append({"row": n, "error": f"unknown account_id {body.account_id}"})
        elif body.beneficiary_id not in valid_bens:
            errors.append({"row": n, "error": f"unknown beneficiary_id {body.beneficiary_id}"})
        else:
            bodies.append(body)
    if errors:
        raise HTTPException(422, {"message": "Batch rejected", "errors": errors})

    batch_id = str(uuid.uuid4())
    created = [services.create_payment(db, user, b, batch_id=batch_id) for b in bodies]
    audit.record(db, user.username, "BATCH_UPLOADED", "batch", batch_id,
                 {"rows": len(created), "total_inr": to_inr(sum(p.amount_paise for p in created))})
    db.commit()
    return {"batch_id": batch_id, "count": len(created),
            "total": to_inr(sum(p.amount_paise for p in created))}


@app.get("/api/payments", tags=["payments"])
def list_payments(_: AnyUser, db: DB, status_: Annotated[PaymentStatus | None, Query(alias="status")] = None,
                  limit: int = Query(100, le=500)):
    q = select(Payment).order_by(Payment.id.desc()).limit(limit)
    if status_:
        q = q.where(Payment.status == status_)
    return [services.payment_out(p) for p in db.scalars(q).unique()]


def _get_payment(db: Session, pid: int) -> Payment:
    p = db.get(Payment, pid)
    if not p:
        raise HTTPException(404, f"Payment {pid} not found")
    return p


@app.post("/api/payments/{pid}/approve", tags=["payments"])
def approve(pid: int, user: Checker, db: DB):
    p = services.approve_payment(db, user, _get_payment(db, pid))
    db.commit()
    return services.payment_out(p)


@app.post("/api/payments/{pid}/reject", tags=["payments"])
def reject(pid: int, body: RejectBody, user: Checker, db: DB):
    p = services.reject_payment(db, user, _get_payment(db, pid), body.reason)
    db.commit()
    return services.payment_out(p)


@app.post("/api/batches/{batch_id}/approve", tags=["payments"])
def approve_batch(batch_id: str, user: Checker, db: DB):
    pending = list(db.scalars(select(Payment).where(Payment.batch_id == batch_id,
                                                    Payment.status == PaymentStatus.PENDING)).unique())
    if not pending:
        raise HTTPException(404, "No pending payments in this batch")
    results = [services.approve_payment(db, user, p) for p in pending]
    db.commit()
    return {"batch_id": batch_id,
            "executed": sum(p.status == PaymentStatus.EXECUTED for p in results),
            "failed": sum(p.status == PaymentStatus.FAILED for p in results)}


# ---------------- invoices & cash flow ----------------

@app.get("/api/invoices", tags=["invoices"])
def list_invoices(_: AnyUser, db: DB):
    return [services.invoice_out(i) for i in db.scalars(select(Invoice).order_by(Invoice.due_date))]


@app.post("/api/invoices", status_code=201, tags=["invoices"])
def create_invoice(body: InvoiceCreate, user: Annotated[User, Depends(require_role(Role.MAKER, Role.ADMIN))], db: DB):
    inv = services.create_invoice(db, user, body)
    db.commit()
    return services.invoice_out(inv)


@app.post("/api/invoices/{iid}/mark-paid", tags=["invoices"])
def mark_paid(iid: int, user: Annotated[User, Depends(require_role(Role.MAKER, Role.ADMIN))], db: DB,
              account_id: int = 1):
    inv = db.get(Invoice, iid)
    if not inv:
        raise HTTPException(404, "Invoice not found")
    if inv.status == InvoiceStatus.PAID:
        raise HTTPException(409, "Invoice already paid")
    acct = db.get(Account, account_id)
    if not acct:
        raise HTTPException(404, "Account not found")
    inv.status = InvoiceStatus.PAID
    acct.balance_paise += inv.total_paise
    audit.record(db, user.username, "INVOICE_PAID", "invoice", inv.number,
                 {"credited_account": account_id, "amount_inr": to_inr(inv.total_paise)})
    db.commit()
    return services.invoice_out(inv)


@app.get("/api/cashflow", tags=["invoices"])
def cashflow(_: AnyUser, db: DB, days: int = Query(30, ge=1, le=180)):
    return services.cashflow_forecast(db, days)


# ---------------- audit ----------------

Auditor = Annotated[User, Depends(require_role(Role.ADMIN, Role.CHECKER))]


@app.get("/api/audit", tags=["audit"])
def audit_log(_: Auditor, db: DB, limit: int = Query(200, le=1000)):
    rows = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit))
    return [{"id": r.id, "ts": r.ts, "actor": r.actor, "action": r.action, "entity": r.entity,
             "entity_id": r.entity_id, "details": r.details, "hash": r.hash[:12]} for r in rows]


@app.get("/api/audit/verify", tags=["audit"])
def audit_verify(_: Auditor, db: DB):
    return audit.verify(db)
