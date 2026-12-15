import os

os.environ["DATABASE_URL"] = "sqlite://"  # fresh in-memory DB, must be set before importing the app
os.environ["JWT_SECRET"] = "test-secret-key-that-is-at-least-32-bytes"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from app.auth import login_guard
from app.db import Base, SessionLocal, engine
from app.main import app
from app.models import AuditLog
from app.seed import DEMO_PASSWORD


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    login_guard.reset()
    with TestClient(app) as c:  # runs lifespan -> create tables + seed
        yield c


def auth(client, user):
    r = client.post("/api/auth/login", data={"username": user, "password": DEMO_PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def new_payment(client, h, key="key-00000001", amount="1500.00", **kw):
    body = {"account_id": 1, "beneficiary_id": 1, "amount": amount, "purpose": "Packaging material", **kw}
    return client.post("/api/payments", json=body, headers={**h, "Idempotency-Key": key})


def balance(client, h, acct=1):
    return next(a["balance"] for a in client.get("/api/accounts", headers=h).json() if a["id"] == acct)


# ---------- auth ----------

def test_bad_password_and_lockout(client):
    for _ in range(5):
        assert client.post("/api/auth/login", data={"username": "maker1", "password": "wrong"}).status_code == 401
    r = client.post("/api/auth/login", data={"username": "maker1", "password": DEMO_PASSWORD})
    assert r.status_code == 429


def test_requires_token(client):
    assert client.get("/api/accounts").status_code == 401


# ---------- maker-checker ----------

def test_maker_checker_flow_debits_balance(client):
    m, c = auth(client, "maker1"), auth(client, "checker1")
    start = balance(client, m)
    p = new_payment(client, m).json()
    assert p["status"] == "PENDING"
    assert balance(client, m) == start  # nothing moves before approval

    r = client.post(f"/api/payments/{p['id']}/approve", headers=c)
    assert r.status_code == 200 and r.json()["status"] == "EXECUTED"
    assert r.json()["reference"].startswith("SMEB")
    assert balance(client, m) == pytest.approx(start - 1500)


def test_maker_cannot_approve(client):
    m = auth(client, "maker1")
    p = new_payment(client, m).json()
    assert client.post(f"/api/payments/{p['id']}/approve", headers=m).status_code == 403


def test_double_approval_conflict(client):
    m, c = auth(client, "maker1"), auth(client, "checker1")
    p = new_payment(client, m).json()
    assert client.post(f"/api/payments/{p['id']}/approve", headers=c).status_code == 200
    assert client.post(f"/api/payments/{p['id']}/approve", headers=c).status_code == 409


def test_insufficient_funds_fails_without_overdraft(client):
    m, c = auth(client, "maker1"), auth(client, "checker1")
    # Payroll account (id 2) holds ₹5L; a ₹6L payment must fail and leave the balance untouched
    p = new_payment(client, m, amount="600000", account_id=2).json()
    r = client.post(f"/api/payments/{p['id']}/approve", headers=c).json()
    assert r["status"] == "FAILED" and r["failure_reason"] == "Insufficient balance"
    assert balance(client, m, 2) == 500000


def test_reject(client):
    m, c = auth(client, "maker1"), auth(client, "checker1")
    p = new_payment(client, m).json()
    r = client.post(f"/api/payments/{p['id']}/reject", json={"reason": "Wrong vendor"}, headers=c)
    assert r.json()["status"] == "REJECTED"


def test_per_transaction_limit(client):
    m = auth(client, "maker1")
    assert new_payment(client, m, amount="1000000.01").status_code == 422


# ---------- idempotency ----------

def test_idempotent_retry_returns_same_payment(client):
    m = auth(client, "maker1")
    r1 = new_payment(client, m, key="retry-key-123")
    r2 = new_payment(client, m, key="retry-key-123", amount="1500")  # same meaning, different formatting
    assert r1.status_code == 201 and r2.status_code == 200
    assert r2.headers["Idempotent-Replay"] == "true"
    assert r1.json()["id"] == r2.json()["id"]
    assert len(client.get("/api/payments", headers=m).json()) == 1


def test_idempotency_key_reuse_with_different_body(client):
    m = auth(client, "maker1")
    new_payment(client, m, key="reuse-key-123")
    assert new_payment(client, m, key="reuse-key-123", amount="9999").status_code == 409


def test_idempotency_key_required(client):
    m = auth(client, "maker1")
    r = client.post("/api/payments", json={"account_id": 1, "beneficiary_id": 1, "amount": "1", "purpose": "abc"}, headers=m)
    assert r.status_code == 422


# ---------- bulk ----------

def test_bulk_upload_rejects_whole_batch_on_bad_row(client):
    m = auth(client, "maker1")
    csv = "account_id,beneficiary_id,amount,purpose\n1,1,1000,Ok row\n1,99,500,Bad beneficiary\n1,2,abc,Bad amount\n"
    r = client.post("/api/payments/bulk", files={"file": ("b.csv", csv, "text/csv")}, headers=m)
    assert r.status_code == 422
    assert [e["row"] for e in r.json()["detail"]["errors"]] == [3, 4]
    assert client.get("/api/payments", headers=m).json() == []


def test_bulk_upload_and_batch_approve(client):
    m, c = auth(client, "maker1"), auth(client, "checker1")
    csv = "account_id,beneficiary_id,amount,purpose\n1,1,1000,Salary A\n1,2,\"2,500.50\",Salary B\n"
    r = client.post("/api/payments/bulk", files={"file": ("b.csv", csv, "text/csv")}, headers=m)
    assert r.status_code == 201 and r.json()["count"] == 2 and r.json()["total"] == 3500.5
    res = client.post(f"/api/batches/{r.json()['batch_id']}/approve", headers=c).json()
    assert res == {"batch_id": r.json()["batch_id"], "executed": 2, "failed": 0}


# ---------- invoices / GST ----------

def test_gst_intra_vs_inter_state(client):
    m = auth(client, "maker1")
    base = {"customer_name": "Acme", "taxable_amount": "1000", "gst_rate": 18, "due_date": "2030-01-01"}
    intra = client.post("/api/invoices", json={**base, "customer_gstin": "27ABCDE1234F1Z5"}, headers=m).json()
    inter = client.post("/api/invoices", json={**base, "customer_gstin": "07ABCDE1234F1Z5"}, headers=m).json()
    assert (intra["cgst"], intra["sgst"], intra["igst"], intra["total"]) == (90, 90, 0, 1180)
    assert (inter["cgst"], inter["sgst"], inter["igst"], inter["total"]) == (0, 0, 180, 1180)


def test_invalid_gst_rate_and_gstin(client):
    m = auth(client, "maker1")
    base = {"customer_name": "Acme", "taxable_amount": "1000", "due_date": "2030-01-01"}
    assert client.post("/api/invoices", json={**base, "gst_rate": 12}, headers=m).status_code == 422
    assert client.post("/api/invoices", json={**base, "gst_rate": 18, "customer_gstin": "BAD"}, headers=m).status_code == 422


def test_mark_paid_credits_account_once(client):
    m = auth(client, "maker1")
    start = balance(client, m)
    inv = client.get("/api/invoices", headers=m).json()[0]
    assert client.post(f"/api/invoices/{inv['id']}/mark-paid", headers=m).status_code == 200
    assert balance(client, m) == pytest.approx(start + inv["total"])
    assert client.post(f"/api/invoices/{inv['id']}/mark-paid", headers=m).status_code == 409


def test_cashflow_forecast(client):
    m = auth(client, "maker1")
    cf = client.get("/api/cashflow?days=30", headers=m).json()
    assert len(cf["days"]) == 31
    assert cf["days"][-1]["balance"] > cf["opening_balance"]  # seeded invoices are all receivable within 30 days


# ---------- audit ----------

def test_audit_chain_detects_tampering(client):
    m, a = auth(client, "maker1"), auth(client, "admin1")
    new_payment(client, m)
    assert client.get("/api/audit/verify", headers=a).json()["valid"] is True
    assert client.get("/api/audit", headers=m).status_code == 403  # makers can't read the audit trail

    with SessionLocal() as db:  # simulate someone editing history directly in the DB
        db.execute(update(AuditLog).where(AuditLog.action == "PAYMENT_CREATED").values(details='{"amount_inr": 1}'))
        db.commit()
    v = client.get("/api/audit/verify", headers=a).json()
    assert v["valid"] is False and v["broken_at_id"] is not None
