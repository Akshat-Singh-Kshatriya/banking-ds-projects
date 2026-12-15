from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, Field, field_validator

GSTIN_RE = r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$"
IFSC_RE = r"^[A-Z]{4}0[A-Z0-9]{6}$"
ALLOWED_GST_RATES = {0, 5, 18, 40}  # GST slabs after the Sept-2025 rationalisation

Money = Decimal


def to_paise(amount: Decimal) -> int:
    return int((amount * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def to_inr(paise: int) -> float:
    return round(paise / 100, 2)


class PaymentCreate(BaseModel):
    account_id: int
    beneficiary_id: int
    amount: Money = Field(gt=0, max_digits=14, decimal_places=2, description="Amount in ₹")
    purpose: str = Field(min_length=3, max_length=140)


class RejectBody(BaseModel):
    reason: str = Field(min_length=3, max_length=200)


class BeneficiaryCreate(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    account_no: str = Field(pattern=r"^\d{9,18}$")
    ifsc: str = Field(pattern=IFSC_RE)


class InvoiceCreate(BaseModel):
    customer_name: str = Field(min_length=2, max_length=100)
    customer_gstin: str | None = Field(default=None, pattern=GSTIN_RE)
    taxable_amount: Money = Field(gt=0, max_digits=14, decimal_places=2)
    gst_rate: int
    due_date: date

    @field_validator("gst_rate")
    @classmethod
    def _rate(cls, v: int) -> int:
        if v not in ALLOWED_GST_RATES:
            raise ValueError(f"gst_rate must be one of {sorted(ALLOWED_GST_RATES)}")
        return v
