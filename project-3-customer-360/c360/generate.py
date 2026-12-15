"""Synthetic retail-banking customer base.

Real customer data is (rightly) unavailable, so this builds a realistic stand-in:
demographics, product holdings, 12 months of balances/transactions, and *future*
outcomes (bought FD / credit card / personal loan, churned) driven by plausible
behavioural signals plus noise. Models must learn those signals from features only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BRANCHES = ["Andheri", "Bandra", "Powai", "Thane", "Pune Camp", "Koregaon Park", "Nashik Road", "Navi Mumbai"]
OCCUPATIONS = ["Salaried", "Self-employed", "Business owner", "Student", "Retired"]
OCC_P = [0.52, 0.16, 0.10, 0.10, 0.12]
OCC_INCOME = {"Salaried": 55_000, "Self-employed": 60_000, "Business owner": 95_000, "Student": 9_000, "Retired": 35_000}
CITY_TIERS = ["Metro", "Tier 1", "Tier 2"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = 6000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    occ = rng.choice(OCCUPATIONS, n, p=OCC_P)
    age = np.where(occ == "Student", rng.integers(18, 25, n),
          np.where(occ == "Retired", rng.integers(58, 78, n), rng.integers(22, 60, n)))
    tier = rng.choice(CITY_TIERS, n, p=[0.55, 0.3, 0.15])
    tier_mult = pd.Series(tier).map({"Metro": 1.25, "Tier 1": 1.0, "Tier 2": 0.75}).to_numpy()
    income = np.array([OCC_INCOME[o] for o in occ]) * tier_mult * rng.lognormal(0, 0.45, n)
    income = income.round(-2)
    tenure = rng.integers(1, 240, n)
    salary_credit = (occ == "Salaried") & (rng.random(n) < 0.7)

    # Holdings (current state)
    has_fd = rng.random(n) < _sigmoid(-2.2 + 0.04 * (age - 35) + 0.4 * np.log(income / 40_000))
    has_cc = rng.random(n) < _sigmoid(-1.6 + 0.9 * salary_credit + 0.6 * np.log(income / 40_000) - 1.5 * (occ == "Student"))
    has_pl = rng.random(n) < _sigmoid(-2.8 + 0.5 * salary_credit - 0.03 * (age - 35))
    has_hl = rng.random(n) < _sigmoid(-2.6 + 0.6 * np.log(income / 40_000) + 0.05 * np.clip(age - 28, 0, 15))
    has_mf = rng.random(n) < _sigmoid(-2.0 + 0.5 * np.log(income / 40_000) + 0.4 * (tier == "Metro"))
    has_ins = rng.random(n) < _sigmoid(-1.8 + 0.03 * (age - 30))

    digital = np.clip(rng.poisson(np.clip(22 - 0.35 * (age - 25), 1, None) * (0.6 + 0.6 * rng.random(n))), 0, None)
    avg_balance = (income * rng.lognormal(0.6, 0.7, n) * (1 + 0.004 * tenure) * (1 + 1.5 * (occ == "Retired"))).round(-1)

    # A hidden "disengagement" factor drives balance decline, inactivity, complaints AND future churn.
    disengaged = rng.random(n) < 0.14
    trend = np.where(disengaged, rng.uniform(0.25, 0.85, n), rng.uniform(0.85, 1.25, n))
    last_txn_days = np.where(disengaged, rng.integers(10, 120, n), rng.integers(0, 20, n))
    txn_90d = np.clip(rng.poisson(np.where(disengaged, 12, 55) * (0.5 + digital / 30)), 0, None)
    complaints_90d = rng.poisson(np.where(disengaged, 0.7, 0.1))
    upi_30d = np.clip(rng.poisson(np.clip(digital * 1.4, 0, None)), 0, None)
    card_spend_30d = np.where(has_cc, (income * rng.uniform(0.05, 0.45, n)).round(-1), 0)
    dnd = rng.random(n) < 0.05  # customer opted out of marketing calls
    n_products = 1 + has_fd + has_cc + has_pl + has_hl + has_mf + has_ins

    # Monthly history: balances follow the trend over the last 3 months
    months = pd.period_range(end=pd.Timestamp.today().to_period("M") - 1, periods=12, freq="M")
    hist = []
    for i, m in enumerate(months):
        f = np.where(i < 9, 1.0, 1.0 + (trend - 1.0) * (i - 8) / 3)  # 9 flat months then the drift
        bal = avg_balance / ((1 + trend) / 2) * f * rng.lognormal(0, 0.08, n)
        credits = income * (0.9 + 0.2 * rng.random(n)) * np.where(disengaged & (i >= 9), 0.6, 1)
        hist.append(pd.DataFrame({"customer_id": np.arange(n), "month": str(m),
                                  "end_balance": bal.round(-1), "credits": credits.round(-1),
                                  "debits": (credits * rng.uniform(0.75, 1.05, n)).round(-1)}))
    history = pd.concat(hist, ignore_index=True)

    # Future outcomes (next 90 days) - the labels
    idle = avg_balance / np.maximum(income, 1)
    p_fd = _sigmoid(-4.0 + 0.9 * np.log1p(idle) + 0.03 * (age - 35) + 0.6 * (occ == "Retired") - 0.8 * disengaged)
    p_cc = _sigmoid(-4.2 + 1.3 * salary_credit + 0.8 * np.log(income / 40_000) + 0.04 * digital
                    + 0.5 * (tier == "Metro") - 2.0 * (occ == "Student") - 0.8 * disengaged)
    # Personal-loan need: salaried, spending more than usual (card spend up, balance dipping), not yet disengaged
    p_pl = _sigmoid(-5.0 + 1.5 * salary_credit + 0.7 * np.log(income / 40_000)
                    + 1.3 * ((trend < 0.95) & ~disengaged) + 0.04 * card_spend_30d / 1000
                    - 0.05 * np.clip(age - 40, 0, None) - 1.5 * (occ == "Student"))
    p_churn = _sigmoid(-3.6 + 2.2 * disengaged + 0.6 * complaints_90d + 0.012 * last_txn_days
                       - 0.35 * (n_products - 1) - 0.9 * salary_credit - 0.003 * tenure)
    bought_fd = (rng.random(n) < p_fd) & ~has_fd
    bought_cc = (rng.random(n) < p_cc) & ~has_cc
    bought_pl = (rng.random(n) < p_pl) & ~has_pl
    churned = rng.random(n) < p_churn

    cust = pd.DataFrame({
        "customer_id": np.arange(n), "customer_code": [f"C{i:05d}" for i in range(n)],
        "age": age, "occupation": occ, "city_tier": tier,
        "branch": rng.choice(BRANCHES, n), "rm_id": [f"RM{r:02d}" for r in rng.integers(1, 17, n)],
        "monthly_income": income, "tenure_months": tenure, "salary_credit": salary_credit,
        "avg_balance": avg_balance, "balance_trend_3m": trend.round(3),
        "last_txn_days": last_txn_days, "txn_count_90d": txn_90d,
        "txn_value_90d": (txn_90d * income / 25 * rng.uniform(0.6, 1.4, n)).round(-1),
        "digital_logins_30d": digital, "upi_txn_30d": upi_30d, "card_spend_30d": card_spend_30d,
        "complaints_90d": complaints_90d, "do_not_contact": dnd,
        "has_fd": has_fd, "has_credit_card": has_cc, "has_personal_loan": has_pl,
        "has_home_loan": has_hl, "has_mutual_fund": has_mf, "has_insurance": has_ins,
        "n_products": n_products,
        # labels (would come from the *next* quarter in real life)
        "y_fd": bought_fd, "y_credit_card": bought_cc, "y_personal_loan": bought_pl, "y_churn": churned,
    })
    return cust, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c, h = generate(a.n, a.seed)
    c.to_csv(out / "customers.csv", index=False)
    h.to_csv(out / "monthly_history.csv", index=False)
    print(f"wrote {len(c)} customers, {len(h)} monthly rows to {out}")
    print(c[["y_fd", "y_credit_card", "y_personal_loan", "y_churn"]].mean().round(3).to_string())
