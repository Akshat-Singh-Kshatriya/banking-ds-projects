"""Runtime settings, read from environment variables with safe demo defaults."""
import os
import secrets


class Settings:
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./sme_banking.db")
    # No hard-coded secret: if JWT_SECRET is unset a random one is generated per
    # process (tokens then expire on restart, which is fine for a demo).
    JWT_SECRET: str = os.getenv("JWT_SECRET") or secrets.token_urlsafe(32)
    JWT_TTL_MINUTES: int = int(os.getenv("JWT_TTL_MINUTES", "30"))
    # Per-transaction limit (₹10 lakh) - larger amounts are refused outright.
    MAX_PAYMENT_PAISE: int = int(os.getenv("MAX_PAYMENT_PAISE", str(10_00_000 * 100)))
    # Business's own GST state code (27 = Maharashtra). Decides CGST+SGST vs IGST.
    BUSINESS_STATE_CODE: str = os.getenv("BUSINESS_STATE_CODE", "27")
    LOGIN_MAX_FAILURES: int = 5
    LOGIN_LOCK_SECONDS: int = 300


settings = Settings()
