"""Paths, data source and every business assumption in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Churn_XYZ_v1.0.csv"
DASHBOARD = ROOT / "data" / "dashboard"
SQL = ROOT / "sql"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Source: Palembangan, R. P. (2025). Dataset Customer Churn PT XYZ (v1.0). Zenodo.
# https://doi.org/10.5281/zenodo.17276615  (CC-BY 4.0)
DATA_URL = "https://zenodo.org/records/17276615/files/Churn_XYZ_v1.0.csv?download=1"
DATA_MD5 = "776fe1ec92e4f6648150bf50714a43ec"

SEED = 42
IDR_PER_INR = 190  # mid-market, Dec 2026 (quotes ranged ~184-194)

# Columns that are known only after (or because of) the outcome. Never model features.
LEAKY_COLUMNS = [
    "LastDteOpen", "LastExpDate", "TotalActiveCard", "CustVisaCard", "CustMastercardCard",
    "Trx2024", "Trx2025", "LastTrxDate", "MonthsSinceLastTrx", "TotalBillingAmount",
    "UsagePercent", "TotalActiveMonths", "AvgTrxPerMonth", "Counttrx", "Churn",
]

NUM_FEATS = ["age", "log_credit_limit", "tenure_months", "trx_2022", "trx_2023", "trx_change_pct"]
CAT_FEATS = ["gender", "marital_status"]
FEATS = NUM_FEATS + CAT_FEATS

# ---- Economics (IDR) -------------------------------------------------------
ASSUMPTIONS = {
    "interchange_rate": 0.015,     # issuer share of merchant discount on spend
    "revolve_share": 0.30,         # share of the monthly bill carried as revolving balance
    "apr": 0.21,                   # ~1.75%/month, Bank Indonesia card-interest cap
    "cost_to_serve_idr": 200_000,  # annual servicing cost per card
    "clv_years": 3,                # value horizon, roughly one renewal cycle
    "discount_rate": 0.10,
    "contact_cost_idr": 15_000,    # RM call / SMS / app push per targeted customer
}

# Incentive is paid to every customer who renews after the offer, including those who
# would have renewed anyway (deadweight).
OFFERS = {
    "Annual fee waiver": 300_000,
    "Spend-based cashback": 200_000,
    "Credit limit increase": 150_000,  # expected incremental credit cost
}

# P(a customer who would lapse renews because of the offer), by engagement segment.
# Directional assumptions, to be replaced by a pilot test; stress-tested 0.5x-1.5x.
SAVE_RATE = {
    "Annual fee waiver":     {"Dormant": 0.10, "Declining": 0.12, "Stable": 0.15},
    "Spend-based cashback":  {"Dormant": 0.06, "Declining": 0.20, "Stable": 0.10},
    "Credit limit increase": {"Dormant": 0.04, "Declining": 0.10, "Stable": 0.15},
}

PRETTY = {
    "age": "Age", "log_credit_limit": "Credit limit (log)", "tenure_months": "Tenure (months)",
    "trx_2022": "Transactions 2022", "trx_2023": "Transactions 2023",
    "trx_change_pct": "Txn change 2023 vs 2022", "gender": "Gender",
    "marital_status": "Marital status",
}
