"""Synthetic retail-loan book shaped like a real bank + credit-bureau extract.

Tables (same shape as an Indian lender's data mart, e.g. CIBIL-style bureau data):
  applicants        one row per personal-loan application (2023-01 .. 2024-12)
  bureau_accounts   the applicant's existing credit lines at application time
  bureau_monthly    24 months of days-past-due (DPD) history per bureau account
  bureau_enquiries  credit enquiries made by other lenders before the application
  loan_outcomes     target: 90+ DPD within 12 months of disbursal (the Basel "default")

A hidden credit-behaviour factor drives both the bureau history and the default,
so a model must *infer* risk from the bureau trail, as in reality. Applications in
the last 6 months are slightly riskier (more self-employed, thinner files) so the
out-of-time sample shows realistic population drift (PSI).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EMPLOYMENT = ["Salaried - Govt", "Salaried - Private", "Self-employed Professional", "Self-employed Business"]
EMP_INCOME = [62_000, 55_000, 80_000, 70_000]
EMP_RISK = [-0.6, 0.0, -0.1, 0.45]
PURPOSES = ["Debt consolidation", "Medical", "Wedding", "Home renovation", "Education", "Travel", "Consumer durable"]
PURPOSE_RISK = [0.35, 0.1, 0.15, -0.15, -0.2, 0.2, 0.0]
ACCOUNT_TYPES = ["Credit card", "Personal loan", "Auto loan", "Home loan", "Consumer durable", "Gold loan"]
ACCOUNT_P = [0.34, 0.2, 0.12, 0.08, 0.18, 0.08]
START, END, OOT_START = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"), pd.Timestamp("2024-07-01")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def emi(principal, annual_rate, months):
    r = annual_rate / 12
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


def generate(n: int = 30_000, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = (END - START).days
    app_date = START + pd.to_timedelta(np.sort(rng.integers(0, days, n)), unit="D")
    oot = np.asarray(app_date >= OOT_START)

    emp_p = np.where(oot[:, None], [0.13, 0.42, 0.15, 0.30], [0.17, 0.50, 0.13, 0.20])
    emp_idx = (rng.random(n)[:, None] > np.cumsum(emp_p, axis=1)).sum(axis=1)
    age = np.clip(rng.normal(34, 8, n), 21, 60).astype(int)
    income = (np.array(EMP_INCOME)[emp_idx] * rng.lognormal(0, 0.45, n) * (1 + 0.012 * (age - 30))).round(-2)
    emp_years = np.clip(rng.gamma(2.2, 2.5, n) * (age - 20) / 15, 0.2, age - 20).round(1)
    residence = rng.choice(["Owned", "Rented", "Parental"], n, p=[0.35, 0.45, 0.20])
    dependents = rng.choice([0, 1, 2, 3, 4], n, p=[0.3, 0.25, 0.25, 0.15, 0.05])
    city_tier = rng.choice(["Metro", "Tier 1", "Tier 2", "Tier 3"], n, p=[0.4, 0.3, 0.2, 0.1])
    existing = rng.random(n) < 0.35
    purpose_idx = rng.choice(len(PURPOSES), n, p=[0.22, 0.12, 0.14, 0.16, 0.1, 0.1, 0.16])

    # Hidden credit behaviour (never shown to the model)
    z = rng.normal(0, 1, n) + np.array(EMP_RISK)[emp_idx] * 0.5 + 0.15 * oot

    # Bureau accounts: thin-file (new to credit) more common for young / OOT
    n_acc = rng.poisson(np.clip(2.6 + 0.04 * (age - 30) - 0.6 * oot, 0.3, None))
    acc_owner = np.repeat(np.arange(n), n_acc)
    m = len(acc_owner)
    a_type = rng.choice(ACCOUNT_TYPES, m, p=ACCOUNT_P)
    open_months_before = np.clip(rng.gamma(2.0, 18, m) * (age[acc_owner] - 20) / 14, 1, 300).astype(int)
    sanction = np.select(
        [a_type == "Credit card", a_type == "Home loan", a_type == "Auto loan", a_type == "Gold loan"],
        [income[acc_owner] * rng.uniform(1.0, 3.0, m), income[acc_owner] * rng.uniform(30, 70, m),
         income[acc_owner] * rng.uniform(6, 14, m), income[acc_owner] * rng.uniform(0.5, 2.0, m)],
        income[acc_owner] * rng.uniform(2, 8, m)).round(-3)
    zi = z[acc_owner] + rng.normal(0, 0.45, m)  # account-level behaviour, correlated with the person
    util = np.where(a_type == "Credit card", np.clip(sigmoid(-0.4 + 1.1 * zi + rng.normal(0, 0.7, m)), 0.0, 1.05),
                    np.clip(1 - open_months_before / rng.uniform(36, 240, m), 0.02, 1.0))
    balance = (sanction * util).round(-2)
    acc_emi = np.where(a_type == "Credit card", 0, np.where(a_type == "Gold loan", balance * 0.012,
                       balance / np.clip(rng.uniform(24, 180, m), 12, None) * 1.35)).round(-1)
    active = rng.random(m) < np.where(util > 0.05, 0.92, 0.4)

    # 24 months of DPD history via a delinquency Markov chain (bucket 0=current .. 4=120+)
    hist_len = np.minimum(open_months_before, 24)
    bucket = np.zeros(m, dtype=int)
    rows_acc, rows_mob, rows_dpd, rows_bal = [], [], [], []
    for mob in range(24, 0, -1):  # mob = months before application (24 = oldest)
        live = hist_len >= mob
        p_roll = sigmoid(-4.6 + 1.35 * zi + 1.2 * (bucket > 0))
        p_cure = sigmoid(0.4 - 0.9 * zi)
        u = rng.random(m)
        nb = np.where(bucket == 0, (u < p_roll).astype(int),
             np.where(u < p_cure, 0, np.where(u < p_cure + (1 - p_cure) * 0.55, np.minimum(bucket + 1, 4), bucket)))
        bucket = np.where(live, nb, 0)
        idx = np.flatnonzero(live)
        rows_acc.append(idx)
        rows_mob.append(np.full(len(idx), mob))
        rows_dpd.append(bucket[idx] * 30 + np.where(bucket[idx] > 0, rng.integers(0, 29, len(idx)), 0))
        rows_bal.append((balance[idx] * (1 + 0.01 * mob * (a_type[idx] != "Credit card"))).round(-2))
    acc_idx = np.concatenate(rows_acc)

    # Enquiries in last 12 months: credit-hungry borrowers shop around
    n_enq = rng.poisson(np.clip(np.exp(-0.2 + 0.45 * z), 0, 8))
    enq_owner = np.repeat(np.arange(n), n_enq)
    enq_days_before = rng.integers(1, 365, len(enq_owner))

    # The new loan
    loan_amount = (income * rng.uniform(2, 10, n)).round(-3).clip(50_000, 25_00_000)
    tenure = rng.choice([12, 24, 36, 48, 60], n, p=[0.1, 0.25, 0.35, 0.15, 0.15])
    # Risk-based pricing (Indian personal loans: ~11-24% p.a.). Uses a NOISY view of risk, as pricing grids do.
    rate = np.clip(0.145 + 0.025 * np.tanh(0.6 * z + rng.normal(0, 0.8, n)) + rng.normal(0, 0.01, n), 0.105, 0.24).round(4)
    new_emi = emi(loan_amount, rate, tenure)
    existing_emi = np.bincount(acc_owner, weights=acc_emi * active, minlength=n)
    foir = (existing_emi + new_emi) / income

    logit = (-3.55 + 1.3 * z + 1.6 * np.clip(foir - 0.5, 0, 1) - 0.25 * np.log(income / 50_000)
             - 0.03 * np.clip(emp_years, 0, 10) + 0.25 * (residence == "Rented") + 0.12 * (dependents >= 3)
             + np.array(PURPOSE_RISK)[purpose_idx] - 0.25 * existing + 0.15 * (n_acc == 0)
             - 0.012 * np.clip(age - 25, 0, 20))
    pd_true = sigmoid(logit)
    default = rng.random(n) < pd_true

    ids = np.array([f"A{i:06d}" for i in range(n)])
    acc_ids = np.array([f"B{i:07d}" for i in range(m)])
    return {
        "applicants": pd.DataFrame({
            "applicant_id": ids, "application_date": pd.DatetimeIndex(app_date).date, "age": age,
            "employment_type": np.array(EMPLOYMENT)[emp_idx], "employment_years": emp_years,
            "monthly_income": income, "residence_type": residence, "dependents": dependents,
            "city_tier": city_tier, "existing_customer": existing, "loan_purpose": np.array(PURPOSES)[purpose_idx],
            "loan_amount": loan_amount, "tenure_months": tenure, "interest_rate": rate,
            "new_emi": new_emi.round(2)}),
        "bureau_accounts": pd.DataFrame({
            "account_id": acc_ids, "applicant_id": ids[acc_owner], "account_type": a_type,
            "months_since_open": open_months_before, "sanctioned_amount": sanction, "current_balance": balance,
            "emi": acc_emi, "is_active": active}),
        "bureau_monthly": pd.DataFrame({
            "account_id": acc_ids[acc_idx], "applicant_id": ids[acc_owner[acc_idx]],
            "months_before_app": np.concatenate(rows_mob), "dpd": np.concatenate(rows_dpd),
            "balance": np.concatenate(rows_bal)}),
        "bureau_enquiries": pd.DataFrame({
            "applicant_id": ids[enq_owner], "days_before_app": enq_days_before,
            "enquiry_purpose": rng.choice(["Personal loan", "Credit card", "Auto loan", "Business loan"], len(enq_owner))}),
        "loan_outcomes": pd.DataFrame({"applicant_id": ids, "default_12m": default.astype(int)}),
    }


def save(tables: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    a = ap.parse_args()
    t = generate(a.n, a.seed)
    save(t, Path(a.out))
    for k, v in t.items():
        print(f"{k:18s} {len(v):>10,} rows")
    print(f"default rate: {t['loan_outcomes'].default_12m.mean():.2%}")
