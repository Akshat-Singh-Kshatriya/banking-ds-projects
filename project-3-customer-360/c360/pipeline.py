"""Customer 360 pipeline: features -> RFM -> segments -> propensity/churn models -> next best action."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"

TARGETS = {"fd": "y_fd", "credit_card": "y_credit_card", "personal_loan": "y_personal_loan", "churn": "y_churn"}

# Illustrative annual revenue to the bank per conversion (₹). State these assumptions in interviews.
PRODUCT_VALUE = {"fd": 3_000, "credit_card": 4_500, "personal_loan": 12_000}
RETENTION_SAVE_RATE = 0.30   # share of at-risk customers a retention call keeps
MIN_EXPECTED_VALUE = 150     # below this, don't call: avoids over-contacting customers

NUMERIC = ["age", "monthly_income", "tenure_months", "avg_balance", "balance_trend_3m", "last_txn_days",
           "txn_count_90d", "txn_value_90d", "digital_logins_30d", "upi_txn_30d", "card_spend_30d",
           "complaints_90d", "n_products", "idle_balance_ratio",
           # computed in PostgreSQL (sql/02_features.sql)
           "R", "F", "M", "balance_ratio_3v3", "balance_slope_6m", "credit_cv_6m", "months_net_outflow_6m"]
FLAGS = ["salary_credit", "has_fd", "has_credit_card", "has_personal_loan", "has_home_loan",
         "has_mutual_fund", "has_insurance", "occ_Salaried", "occ_Self-employed", "occ_Business owner",
         "occ_Student", "occ_Retired", "tier_Metro", "tier_Tier 1", "tier_Tier 2"]
FEATURES = NUMERIC + FLAGS


def build_features(c: pd.DataFrame) -> pd.DataFrame:
    df = c.copy()
    df["idle_balance_ratio"] = df["avg_balance"] / df["monthly_income"].clip(lower=1)
    for o in ["Salaried", "Self-employed", "Business owner", "Student", "Retired"]:
        df[f"occ_{o}"] = df["occupation"] == o
    for t in ["Metro", "Tier 1", "Tier 2"]:
        df[f"tier_{t}"] = df["city_tier"] == t
    df[FLAGS] = df[FLAGS].astype(int)
    return df


SEG_COLS = ["avg_balance", "monthly_income", "n_products", "digital_logins_30d", "txn_count_90d", "age",
            "balance_trend_3m"]


def segment(df: pd.DataFrame, k: int = 5, seed: int = 0):
    X = df[SEG_COLS].copy()
    X["avg_balance"] = np.log1p(X["avg_balance"])
    X["monthly_income"] = np.log1p(X["monthly_income"])
    scaler = StandardScaler().fit(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaler.transform(X))
    labels = km.labels_
    names = name_segments(df.assign(_seg=labels).groupby("_seg")[SEG_COLS].median())
    return pd.Series(labels, index=df.index).map(names), scaler, km, names


def name_segments(cent: pd.DataFrame) -> dict:
    """Greedy, readable names from cluster medians, so segments mean something to an RM."""
    names, left = {}, set(cent.index)
    rules = [("Slipping away", lambda c: -c["balance_trend_3m"]),
             ("Affluent savers", lambda c: c["avg_balance"]),
             ("Digital natives", lambda c: c["digital_logins_30d"] - c["age"] / 3),
             ("Engaged multi-product", lambda c: c["n_products"] + c["txn_count_90d"] / 50)]
    for name, score in rules:
        if not left:
            break
        best = max(left, key=lambda i: score(cent.loc[i]))
        names[best] = name
        left.remove(best)
    for i in left:
        names[i] = "Mass retail"
    return names


def lift_at(y_true, scores, frac=0.1) -> float:
    n = max(1, int(len(scores) * frac))
    top = np.argsort(-np.asarray(scores))[:n]
    base = np.mean(y_true)
    return float(np.mean(np.asarray(y_true)[top]) / base) if base > 0 else float("nan")


def train_models(df: pd.DataFrame, seed: int = 0):
    idx_train, idx_test = train_test_split(df.index, test_size=0.3, random_state=seed, stratify=df["y_churn"])
    models, metrics, importances = {}, {}, {}
    for name, target in TARGETS.items():
        # Only customers who don't already own the product are eligible to "buy" it.
        hold_col = {"fd": "has_fd", "credit_card": "has_credit_card", "personal_loan": "has_personal_loan"}.get(name)
        tr = df.loc[idx_train]
        te = df.loc[idx_test]
        if hold_col:
            tr, te = tr[tr[hold_col] == 0], te[te[hold_col] == 0]
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               l2_regularization=1.0, class_weight="balanced", random_state=seed)
        model.fit(tr[FEATURES], tr[target].astype(int))
        p = model.predict_proba(te[FEATURES])[:, 1]
        y = te[target].astype(int).to_numpy()
        metrics[name] = {"roc_auc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3),
                         "base_rate": round(float(y.mean()), 4), "lift_top10pct": round(lift_at(y, p), 2),
                         "n_test": int(len(y))}
        imp = permutation_importance(model, te[FEATURES], y, scoring="roc_auc", n_repeats=3, random_state=seed)
        importances[name] = (pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
                             .head(8).round(4).to_dict())
        models[name] = model
    return models, metrics, importances, idx_test


def reasons(row: pd.Series, action: str) -> list[str]:
    """Plain-language talking points an RM can actually use on the call."""
    r = []
    inr = lambda v: f"₹{v:,.0f}"
    if action == "fd":
        if row["idle_balance_ratio"] > 3:
            r.append(f"Idle balance {inr(row['avg_balance'])} ≈ {row['idle_balance_ratio']:.0f}× monthly income, no FD")
        if row["age"] >= 55:
            r.append("Senior customer: highlight senior-citizen FD rate")
    elif action == "credit_card":
        if row["salary_credit"]:
            r.append("Salary credited to us but no credit card")
        if row["digital_logins_30d"] >= 15:
            r.append(f"Digitally active ({row['digital_logins_30d']} logins/30d): offer instant card on app")
        if row["upi_txn_30d"] >= 20:
            r.append(f"{row['upi_txn_30d']} UPI payments/30d: pitch rewards on spends")
    elif action == "personal_loan":
        if row["salary_credit"]:
            r.append("Salaried with salary account: eligible for pre-approved offer")
        if row["balance_trend_3m"] < 0.95:
            r.append(f"Balance down {100 * (1 - row['balance_trend_3m']):.0f}% in 3 months: possible funding need")
        if row["card_spend_30d"] > 20_000:
            r.append(f"High card spend {inr(row['card_spend_30d'])}/month: offer to consolidate")
    elif action == "retention":
        if row["balance_trend_3m"] < 0.8:
            r.append(f"Balance fell {100 * (1 - row['balance_trend_3m']):.0f}% in 3 months")
        if row["last_txn_days"] > 30:
            r.append(f"No transaction for {row['last_txn_days']} days")
        if row["complaints_90d"] > 0:
            r.append(f"{row['complaints_90d']} complaint(s) in 90 days: resolve first, don't sell")
    return r or ["Model score above threshold"]


ELIGIBILITY = {
    # Simple, explainable product rules applied *before* ranking ("fair to customer").
    "fd": lambda d: d["has_fd"] == 0,
    "credit_card": lambda d: (d["has_credit_card"] == 0) & (d["age"] >= 21) & (d["monthly_income"] >= 20_000),
    "personal_loan": lambda d: (d["has_personal_loan"] == 0) & d["age"].between(21, 60)
                               & (d["monthly_income"] >= 25_000) & (d["complaints_90d"] == 0),
}


def next_best_action(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for name, m in models.items():
        out[f"p_{name}"] = m.predict_proba(df[FEATURES])[:, 1]
    # class_weight="balanced" inflates probabilities; rescale each to the true base rate so
    # expected values are in real rupees (simple prior-shift correction).
    for name, target in TARGETS.items():
        raw = out[f"p_{name}"]
        out[f"p_{name}"] = (raw / raw.mean() * df[target].mean()).clip(0, 1)

    annual_value = 0.012 * df["avg_balance"] + 1_500 * df["n_products"]  # rough customer value to the bank
    ev = pd.DataFrame(index=df.index)
    for prod, val in PRODUCT_VALUE.items():
        ev[prod] = np.where(ELIGIBILITY[prod](df), out[f"p_{prod}"] * val, 0.0)
    ev["retention"] = out["p_churn"] * annual_value * RETENTION_SAVE_RATE

    # A customer at real churn risk gets a retention call, not a sales pitch.
    at_risk = out["p_churn"] > 0.35
    ev.loc[at_risk, list(PRODUCT_VALUE)] = 0.0

    best = ev.idxmax(axis=1)
    best_ev = ev.max(axis=1)
    out["expected_value"] = best_ev.round(0)
    out["action"] = np.where(df["do_not_contact"].astype(bool), "none (DND)",
                     np.where(best_ev < MIN_EXPECTED_VALUE, "none (low value)", best))
    out["reasons"] = [" · ".join(reasons(df.loc[i], a)) if not a.startswith("none") else ""
                      for i, a in out["action"].items()]
    return out


def run(customers_csv: Path = DATA / "customers.csv", seed: int = 0, schema: str | None = None) -> dict:
    from .db import SCHEMA, build_sql_features
    cust = pd.read_csv(customers_csv)
    hist = pd.read_csv(Path(customers_csv).parent / "monthly_history.csv")
    sql_feats = build_sql_features(cust, hist, schema or SCHEMA)
    df = build_features(cust.merge(sql_feats, on="customer_id", how="left"))
    df["segment"], scaler, km, names = segment(df, seed=seed)
    models, metrics, importances, idx_test = train_models(df, seed=seed)
    nba = next_best_action(df, models)
    scored = df.join(nba)
    scored["in_test_set"] = scored.index.isin(idx_test)

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"models": models, "scaler": scaler, "kmeans": km, "segment_names": names, "features": FEATURES},
                MODELS / "c360.joblib")
    (MODELS / "metrics.json").write_text(json.dumps({"metrics": metrics, "importances": importances}, indent=2))
    scored.to_csv(DATA / "scored.csv", index=False)
    return {"metrics": metrics, "importances": importances, "scored": scored}


if __name__ == "__main__":
    from .generate import generate
    if not (DATA / "customers.csv").exists():
        DATA.mkdir(exist_ok=True)
        c, h = generate()
        c.to_csv(DATA / "customers.csv", index=False)
        h.to_csv(DATA / "monthly_history.csv", index=False)
    res = run()
    print(json.dumps(res["metrics"], indent=2))
    print(res["scored"]["action"].value_counts().to_string())
