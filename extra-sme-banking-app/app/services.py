"""Business logic, kept separate from HTTP routing so it is easy to test and explain."""
import hashlib
import secrets
from datetime import date, timedelta

from fastapi import HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from . import audit
from .config import settings
from .models import (Account, Beneficiary, Invoice, InvoiceStatus, Payment, PaymentStatus,
                     User, utcnow)
from .schemas import InvoiceCreate, PaymentCreate, to_inr, to_paise


# ---------- payments ----------

def request_fingerprint(body: PaymentCreate) -> str:
    """Hash of the *meaning* of the request, so "1000" and "1000.00" match."""
    canon = f"{body.account_id}|{body.beneficiary_id}|{to_paise(body.amount)}|{body.purpose.strip()}"
    return hashlib.sha256(canon.encode()).hexdigest()


def create_payment(db: Session, maker: User, body: PaymentCreate, *, idempotency_key: str | None = None,
                   batch_id: str | None = None) -> Payment:
    if not db.get(Account, body.account_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Account {body.account_id} not found")
    if not db.get(Beneficiary, body.beneficiary_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Beneficiary {body.beneficiary_id} not found")
    amount = to_paise(body.amount)
    if amount > settings.MAX_PAYMENT_PAISE:
        raise HTTPException(422,
                            f"Amount exceeds per-transaction limit of ₹{to_inr(settings.MAX_PAYMENT_PAISE):,.2f}")
    p = Payment(account_id=body.account_id, beneficiary_id=body.beneficiary_id, amount_paise=amount,
                purpose=body.purpose.strip(), maker_id=maker.id, batch_id=batch_id,
                idempotency_key=idempotency_key,
                request_hash=request_fingerprint(body) if idempotency_key else None)
    db.add(p)
    db.flush()
    audit.record(db, maker.username, "PAYMENT_CREATED", "payment", p.id,
                 {"amount_inr": to_inr(amount), "beneficiary_id": body.beneficiary_id, "batch_id": batch_id})
    return p


def approve_payment(db: Session, checker: User, p: Payment) -> Payment:
    """Four-eyes approval + atomic execution.

    Both steps use *conditional* UPDATEs, so two checkers clicking "approve" at the
    same moment cannot both win, and the balance can never go negative.
    """
    if p.maker_id == checker.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Maker cannot approve their own payment (four-eyes rule)")

    claimed = db.execute(
        update(Payment).where(Payment.id == p.id, Payment.status == PaymentStatus.PENDING)
        .values(checker_id=checker.id, decided_at=utcnow(), status=PaymentStatus.EXECUTED)
    ).rowcount
    if claimed != 1:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Payment {p.id} is not pending")

    debited = db.execute(
        update(Account).where(Account.id == p.account_id, Account.balance_paise >= p.amount_paise)
        .values(balance_paise=Account.balance_paise - p.amount_paise)
    ).rowcount

    if debited == 1:
        ref = "SMEB" + "".join(secrets.choice("0123456789") for _ in range(12))
        db.execute(update(Payment).where(Payment.id == p.id).values(reference=ref))
        audit.record(db, checker.username, "PAYMENT_EXECUTED", "payment", p.id,
                     {"amount_inr": to_inr(p.amount_paise), "reference": ref})
    else:
        db.execute(update(Payment).where(Payment.id == p.id)
                   .values(status=PaymentStatus.FAILED, failure_reason="Insufficient balance"))
        audit.record(db, checker.username, "PAYMENT_FAILED", "payment", p.id, {"reason": "Insufficient balance"})
    db.flush()
    db.refresh(p)
    return p


def reject_payment(db: Session, checker: User, p: Payment, reason: str) -> Payment:
    done = db.execute(
        update(Payment).where(Payment.id == p.id, Payment.status == PaymentStatus.PENDING)
        .values(checker_id=checker.id, decided_at=utcnow(), status=PaymentStatus.REJECTED, failure_reason=reason)
    ).rowcount
    if done != 1:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Payment {p.id} is not pending")
    audit.record(db, checker.username, "PAYMENT_REJECTED", "payment", p.id, {"reason": reason})
    db.flush()
    db.refresh(p)
    return p


def payment_out(p: Payment) -> dict:
    return {
        "id": p.id, "account_id": p.account_id, "beneficiary_id": p.beneficiary_id,
        "beneficiary_name": p.beneficiary.name if p.beneficiary else None,
        "amount": to_inr(p.amount_paise), "purpose": p.purpose, "status": p.status.value,
        "maker": p.maker.username if p.maker else None,
        "checker": p.checker.username if p.checker else None,
        "batch_id": p.batch_id, "reference": p.reference, "failure_reason": p.failure_reason,
        "created_at": p.created_at.isoformat() if p.created_at else None,
        "decided_at": p.decided_at.isoformat() if p.decided_at else None,
    }


# ---------- invoices ----------

def compute_gst(taxable_paise: int, rate: int, customer_gstin: str | None) -> dict:
    """Intra-state supply -> CGST + SGST (half each). Inter-state -> IGST."""
    tax = round(taxable_paise * rate / 100)
    inter_state = bool(customer_gstin) and customer_gstin[:2] != settings.BUSINESS_STATE_CODE
    if inter_state:
        return {"cgst_paise": 0, "sgst_paise": 0, "igst_paise": tax}
    half = tax // 2
    return {"cgst_paise": half, "sgst_paise": tax - half, "igst_paise": 0}


def create_invoice(db: Session, user: User, body: InvoiceCreate) -> Invoice:
    taxable = to_paise(body.taxable_amount)
    gst = compute_gst(taxable, body.gst_rate, body.customer_gstin)
    inv = Invoice(number="PENDING", customer_name=body.customer_name, customer_gstin=body.customer_gstin,
                  taxable_paise=taxable, gst_rate=body.gst_rate, total_paise=taxable + sum(gst.values()),
                  issue_date=date.today(), due_date=body.due_date, **gst)
    db.add(inv)
    db.flush()
    inv.number = f"INV-{inv.issue_date.year}-{inv.id:05d}"
    audit.record(db, user.username, "INVOICE_CREATED", "invoice", inv.number, {"total_inr": to_inr(inv.total_paise)})
    return inv


def invoice_out(i: Invoice) -> dict:
    return {
        "id": i.id, "number": i.number, "customer_name": i.customer_name, "customer_gstin": i.customer_gstin,
        "taxable_amount": to_inr(i.taxable_paise), "gst_rate": i.gst_rate,
        "cgst": to_inr(i.cgst_paise), "sgst": to_inr(i.sgst_paise), "igst": to_inr(i.igst_paise),
        "total": to_inr(i.total_paise), "issue_date": i.issue_date.isoformat(),
        "due_date": i.due_date.isoformat(), "status": i.status.value,
        "overdue": i.status == InvoiceStatus.UNPAID and i.due_date < date.today(),
    }


# ---------- cash-flow forecast ----------

def cashflow_forecast(db: Session, days: int) -> dict:
    """Day-by-day projected balance: today's balance + expected invoice receipts
    (by due date; overdue ones assumed today) - payments already queued."""
    today = date.today()
    opening = sum(a.balance_paise for a in db.scalars(select(Account)))
    inflow = {today + timedelta(d): 0 for d in range(days + 1)}
    outflow = dict.fromkeys(inflow, 0)
    for inv in db.scalars(select(Invoice).where(Invoice.status == InvoiceStatus.UNPAID)):
        d = max(inv.due_date, today)
        if d in inflow:
            inflow[d] += inv.total_paise
    for p in db.scalars(select(Payment).where(Payment.status == PaymentStatus.PENDING)):
        outflow[today] += p.amount_paise

    bal, series = opening, []
    for d in sorted(inflow):
        bal += inflow[d] - outflow[d]
        series.append({"date": d.isoformat(), "inflow": to_inr(inflow[d]),
                       "outflow": to_inr(outflow[d]), "balance": to_inr(bal)})
    low = min(series, key=lambda r: r["balance"])
    return {"opening_balance": to_inr(opening), "days": series,
            "lowest_balance": low["balance"], "lowest_on": low["date"]}
