"""Model validation metrics a bank's model-risk team asks for, and the credit-policy economics."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

# ---- Loan economics (state these assumptions in the interview) ----
COST_OF_FUNDS = 0.075     # bank's cost of money
OPEX = 0.015              # servicing cost, % of loan per year
AVG_OUTSTANDING = 0.60    # avg balance over year 1 as share of the disbursed amount
LGD = 0.65                # loss given default for an unsecured personal loan
EAD_SHARE = 0.85          # exposure at default as share of the disbursed amount
PROCESSING_FEE = 0.01     # upfront fee, earned even if the loan later defaults


def discrimination(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(np.max(tpr - fpr)), 4),
            "brier": round(brier_score_loss(y, p), 4), "n": int(len(y)), "bad_rate": round(float(y.mean()), 4)}


def gains_table(y, score, n_bins: int = 10) -> pd.DataFrame:
    """Decile table sorted riskiest (lowest score) first."""
    df = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
    df["band"] = pd.qcut(df["score"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = df.groupby("band", observed=True).agg(min_score=("score", "min"), max_score=("score", "max"),
                                              accounts=("y", "size"), bads=("y", "sum"))
    t["bad_rate"] = (t["bads"] / t["accounts"]).round(4)
    t["cum_bads_captured"] = (t["bads"].cumsum() / t["bads"].sum()).round(3)
    return t.reset_index()


def psi(expected, actual, n_bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 watch, >0.25 investigate/re-develop."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return round(float(np.sum((a - e) * np.log(a / e))), 4)


def csi(binner, features, dev: pd.DataFrame, oot: pd.DataFrame) -> pd.DataFrame:
    """Characteristic Stability Index: PSI per scorecard feature, on its WoE bins."""
    rows = []
    for f in features:
        e = binner.bins[f].labels(dev[f]).value_counts(normalize=True)
        a = binner.bins[f].labels(oot[f]).value_counts(normalize=True)
        idx = e.index.union(a.index)
        e, a = e.reindex(idx).fillna(1e-6).clip(1e-6), a.reindex(idx).fillna(1e-6).clip(1e-6)
        rows.append({"feature": f, "csi": round(float(np.sum((a - e) * np.log(a / e))), 4)})
    return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)


def loan_profit(df: pd.DataFrame) -> pd.Series:
    """Realised 12-month profit per loan: interest margin if it performs, credit loss if it defaults."""
    margin = df["loan_amount"] * AVG_OUTSTANDING * (df["interest_rate"] - COST_OF_FUNDS - OPEX)
    loss = df["loan_amount"] * EAD_SHARE * LGD
    fee = df["loan_amount"] * PROCESSING_FEE
    return fee + np.where(df["default_12m"] == 1, -loss, margin)


def expected_loss(df: pd.DataFrame, pd_: np.ndarray) -> np.ndarray:
    """Basel-style EL = PD x LGD x EAD."""
    return pd_ * LGD * df["loan_amount"].to_numpy() * EAD_SHARE


def cutoff_curve(df: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """Approve everyone at or above each cut-off: approval rate, bad rate and realised profit."""
    d = pd.DataFrame({"score": score, "profit": loan_profit(df), "bad": df["default_12m"].to_numpy()})
    d = d.sort_values("score", ascending=False).reset_index(drop=True)
    d["approved"] = np.arange(1, len(d) + 1)
    d["cum_profit"] = d["profit"].cumsum()
    d["cum_bads"] = d["bad"].cumsum()
    out = d.groupby("score").last().reset_index().sort_values("score", ascending=False)
    out["approval_rate"] = out["approved"] / len(d)
    out["bad_rate"] = out["cum_bads"] / out["approved"]
    return out[["score", "approval_rate", "bad_rate", "cum_profit"]].rename(columns={"score": "cutoff",
                                                                                     "cum_profit": "profit"})


def policy_summary(df: pd.DataFrame, approve: np.ndarray, name: str) -> dict:
    approve = np.asarray(approve, bool)
    prof = loan_profit(df)
    return {"policy": name, "approval_rate": round(float(approve.mean()), 3),
            "bad_rate_approved": round(float(df["default_12m"].to_numpy()[approve].mean()), 4),
            "profit_cr": round(float(prof[approve].sum()) / 1e7, 2),
            "losses_avoided_cr": round(float(-prof[(~approve) & (df["default_12m"].to_numpy() == 1)].sum()) / 1e7, 2)}


def rule_policy(df: pd.DataFrame) -> np.ndarray:
    """Typical judgemental policy used before a scorecard: hard knock-out rules."""
    return ~((df["max_dpd_12m"] >= 60) | (df["foir"] > 0.65) | (df["enquiries_6m"] >= 4))
