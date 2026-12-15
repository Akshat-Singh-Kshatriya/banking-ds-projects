"""Points-based application scorecard on top of WoE features.

Scaling: 600 points = odds of 50 goods : 1 bad, and every 20 points doubles the odds
(PDO = 20). Points per bin are integers, so a credit officer can add them up by hand
and a regulator can audit every one.
"""
import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .woe import FeatureBins, WoEBinner

BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
FACTOR = PDO / math.log(2)
OFFSET = BASE_SCORE - FACTOR * math.log(BASE_ODDS)

READABLE = {
    "foir": "Fixed obligations to income (FOIR)", "max_dpd_12m": "Worst days-past-due, last 12 months",
    "max_dpd_6m": "Worst days-past-due, last 6 months", "max_dpd_24m": "Worst days-past-due, last 24 months",
    "n_30plus_12m": "Months 30+ days late, last 12 months", "months_since_last_delinq": "Months since last late payment",
    "n_roll_forward_12m": "Times an account slipped further behind", "enquiries_3m": "Credit enquiries, last 3 months",
    "enquiries_6m": "Credit enquiries, last 6 months", "cc_utilization": "Credit-card utilisation",
    "outstanding_to_income": "Total debt to monthly income", "monthly_income": "Monthly income",
    "employment_years": "Years in employment", "credit_vintage_months": "Length of credit history",
    "loan_to_income": "Loan amount to monthly income", "employment_type": "Employment type",
    "residence_type": "Residence type", "loan_purpose": "Loan purpose", "existing_customer": "Existing customer",
    "n_unsecured_active": "Active unsecured loans", "balance_growth_6m": "Debt growth, last 6 months",
    "age": "Age", "dependents": "Dependents", "n_accounts": "Number of credit accounts",
    "n_active_accounts": "Active credit accounts", "thin_file": "New to credit", "city_tier": "City tier",
    "tenure_months": "Loan tenure", "loan_amount": "Loan amount",
}


def select_features(binner: WoEBinner, woe_X: pd.DataFrame, min_iv=0.02, max_corr=0.7) -> list[str]:
    """Keep informative features, then drop the weaker of any highly-correlated pair."""
    iv = binner.iv_table()
    cand = [f for f in iv["feature"] if binner.bins[f].iv >= min_iv]
    keep: list[str] = []
    corr = woe_X[cand].corr().abs()
    for f in cand:  # already sorted by IV desc
        if all(corr.loc[f, k] <= max_corr for k in keep):
            keep.append(f)
    return keep


class Scorecard:
    def __init__(self, binner: WoEBinner, features: list[str]):
        self.binner, self.features = binner, list(features)
        self.lr: LogisticRegression | None = None
        self.points: dict[str, dict[str, int]] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        # Iteratively drop features whose coefficient has the wrong sign (would make the
        # scorecard reward risk). With WoE inputs every coefficient must be negative for P(bad).
        while True:
            W = self.binner.transform(X, self.features)
            self.lr = LogisticRegression(max_iter=2000).fit(W, y)
            wrong = [f for f, b in zip(self.features, self.lr.coef_[0]) if b >= 0]
            if not wrong:
                break
            self.features.remove(wrong[0])
        b0, k = self.lr.intercept_[0], len(self.features)
        for f, b in zip(self.features, self.lr.coef_[0]):
            self.points[f] = {lab: int(round(-FACTOR * (b * w + b0 / k) + OFFSET / k))
                              for lab, w in self.binner.bins[f].woe.items()}
        return self

    # ---- scoring ----
    def point_breakdown(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f: self.binner.bins[f].labels(X[f]).map(self.points[f]).fillna(0).astype(int)
                             for f in self.features}, index=X.index)

    def score(self, X: pd.DataFrame) -> pd.Series:
        return self.point_breakdown(X).sum(axis=1)

    @staticmethod
    def pd_from_score(score) -> np.ndarray:
        return 1 / (1 + np.exp((np.asarray(score, float) - OFFSET) / FACTOR))

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.pd_from_score(self.score(X))

    def reason_codes(self, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
        """Adverse-action reasons: where the applicant lost the most points vs the best bin."""
        pts = self.point_breakdown(X)
        best = pd.Series({f: max(self.points[f].values()) for f in self.features})
        lost = best - pts
        out = []
        for i in X.index:
            row = lost.loc[i].sort_values(ascending=False)
            reasons = []
            for f in row.index[:top]:
                if row[f] <= 0:
                    break
                v = X.at[i, f]
                shown = "not available" if pd.isna(v) else (f"{v:,.2f}" if isinstance(v, float) else str(v))
                reasons.append(f"{READABLE.get(f, f)}: {shown} (-{int(row[f])} pts)")
            out.append(reasons)
        return out

    def table(self) -> pd.DataFrame:
        rows = []
        for f in self.features:
            fb: FeatureBins = self.binner.bins[f]
            for lab, p in self.points[f].items():
                r = fb.table.loc[lab]
                rows.append({"feature": f, "description": READABLE.get(f, f), "bin": lab, "points": p,
                             "share": round(r["count"] / fb.table["count"].sum(), 3),
                             "bad_rate": round(r["bad_rate"], 4), "woe": round(r["woe"], 3)})
        return pd.DataFrame(rows)

    def to_json(self) -> str:
        return json.dumps({
            "scaling": {"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO},
            "features": {f: {"kind": self.binner.bins[f].kind, "edges": self.binner.bins[f].edges,
                             "categories": self.binner.bins[f].categories, "points": self.points[f]}
                         for f in self.features}}, indent=2, default=str)
