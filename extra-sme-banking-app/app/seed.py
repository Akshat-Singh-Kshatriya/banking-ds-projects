"""Demo data, created on first start if the database is empty.

Demo login password for all three users comes from the DEMO_PASSWORD env var,
defaulting to the value below. These are local test accounts only.
"""
import os
from datetime import date, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import audit
from .models import Account, Beneficiary, Invoice, InvoiceStatus, Role, User
from .auth import hash_password
from .services import compute_gst

DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "Demo@1234")

DEMO_USERS = [
    ("maker1", "Riya Maker", Role.MAKER),
    ("maker2", "Arjun Maker", Role.MAKER),
    ("checker1", "Neha Checker", Role.CHECKER),
    ("admin1", "Vikram Admin", Role.ADMIN),
]


def seed_if_empty(db: Session) -> None:
    if db.scalar(select(User).limit(1)):
        return
    pw = hash_password(DEMO_PASSWORD)
    users = [User(username=u, full_name=n, role=r, password_hash=pw) for u, n, r in DEMO_USERS]
    db.add_all(users)
    db.add_all([
        Account(name="Current Account", account_no="000105001234", balance_paise=25_00_000 * 100),
        Account(name="Payroll Account", account_no="000105005678", balance_paise=5_00_000 * 100),
    ])
    db.flush()
    db.add_all([
        Beneficiary(name="Shree Packaging Pvt Ltd", account_no="50100123456789", ifsc="HDFC0001234", created_by=users[0].id),
        Beneficiary(name="Mehta Logistics", account_no="9876543210", ifsc="SBIN0005678", created_by=users[0].id),
        Beneficiary(name="Kaveri Raw Materials", account_no="112233445566", ifsc="UTIB0000999", created_by=users[0].id),
        Beneficiary(name="Office Rent - Andheri", account_no="223344556677", ifsc="KKBK0000123", created_by=users[0].id),
    ])
    today = date.today()
    for i, (cust, gstin, amt, rate, due_in) in enumerate([
        ("Sunrise Retail LLP", "27AAPFS1234K1Z5", 1_80_000, 18, -5),     # overdue, intra-state
        ("Northern Traders", "07AAACN5678M1Z2", 3_50_000, 18, 7),        # inter-state (Delhi)
        ("Coastal Foods", "29AABCC9012P1ZX", 95_000, 5, 15),             # inter-state (Karnataka)
        ("Walk-in customer", None, 40_000, 18, 3),                       # B2C
        ("Pune Engineering Works", "27AAACP3456Q1Z8", 6_20_000, 18, 25),
    ], start=1):
        taxable = amt * 100
        gst = compute_gst(taxable, rate, gstin)
        db.add(Invoice(number=f"INV-{today.year}-{i:05d}", customer_name=cust, customer_gstin=gstin,
                       taxable_paise=taxable, gst_rate=rate, total_paise=taxable + sum(gst.values()),
                       issue_date=today - timedelta(days=30), due_date=today + timedelta(days=due_in),
                       status=InvoiceStatus.UNPAID, **gst))
    audit.record(db, "system", "SEEDED", "system", "-", {"users": len(users)})
    db.commit()
