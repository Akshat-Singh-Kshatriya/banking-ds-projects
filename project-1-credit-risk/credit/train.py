"""End-to-end model development: Postgres features -> WoE scorecard + XGBoost challenger ->
validation (dev test + out-of-time) -> credit-policy cut-off -> report.

Run:  python -m credit.train
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from . import evaluate as ev
from .db import connect, query_df
from .scorecard import Scorecard, select_features
from .woe import WoEBinner

ROOT = Path(__file__).resolve().parent.parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
OOT_START = pd.Timestamp("2024-07-01")

NUMERIC = ["age", "employment_years", "monthly_income", "dependents", "loan_amount", "tenure_months",
           "loan_to_income", "foir", "n_accounts", "n_active_accounts", "n_unsecured_active",
           "credit_vintage_months", "outstanding_to_income", "cc_utilization", "max_dpd_6m", "max_dpd_12m",
           "max_dpd_24m", "n_30plus_12m", "months_since_last_delinq", "balance_growth_6m",
           "n_roll_forward_12m", "enquiries_3m", "enquiries_6m", "existing_customer", "thin_file"]
CATEGORICAL = ["employment_type", "residence_type", "city_tier", "loan_purpose"]
# interest_rate is deliberately EXCLUDED: pricing is set *after* the risk decision, so using it leaks the answer.

# Business-logic direction for the challenger (+1 = higher value -> riskier). Keeps XGBoost explainable.
MONOTONE = {"foir": 1, "max_dpd_12m": 1, "max_dpd_6m": 1, "n_30plus_12m": 1, "enquiries_6m": 1,
            "enquiries_3m": 1, "cc_utilization": 1, "n_roll_forward_12m": 1, "outstanding_to_income": 1,
            "monthly_income": -1, "employment_years": -1}


def load_features() -> pd.DataFrame:
    with connect() as conn:
        df = query_df(conn, "SELECT * FROM credit.applicant_features ORDER BY applicant_id")
    df["application_date"] = pd.to_datetime(df["application_date"])
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["interest_rate"] = df["interest_rate"].astype(float)
    df["default_12m"] = df["default_12m"].astype(int)
    return df


def split(df: pd.DataFrame, seed: int = 42):
    dev, oot = df[df["application_date"] < OOT_START], df[df["application_date"] >= OOT_START]
    train, test = train_test_split(dev, test_size=0.25, random_state=seed, stratify=dev["default_12m"])
    return train, test, oot


def xgb_matrix(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    return X.reindex(columns=columns, fill_value=0.0) if columns is not None else X


def train_challenger(train, test, seed=42):
    Xtr = xgb_matrix(train)
    cols = list(Xtr.columns)
    mono = tuple(MONOTONE.get(c, 0) for c in cols)
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=4, min_child_weight=20, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=5, monotone_constraints=mono, eval_metric="auc",
                          early_stopping_rounds=50, random_state=seed, n_jobs=4)
    m.fit(Xtr, train["default_12m"], eval_set=[(xgb_matrix(test, cols), test["default_12m"])], verbose=False)
    return m, cols


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.4f}") -> str:
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def run(seed: int = 42) -> dict:
    df = load_features()
    train, test, oot = split(df, seed)

    # 1) WoE binning + feature selection (fit on TRAIN only)
    binner = WoEBinner(max_bins=8, min_frac=0.05).fit(train, train["default_12m"], NUMERIC, CATEGORICAL)
    iv = binner.iv_table()
    features = select_features(binner, binner.transform(train))

    # 2) Scorecard
    sc = Scorecard(binner, features).fit(train, train["default_12m"])
    s = {k: sc.score(d).to_numpy() for k, d in [("train", train), ("test", test), ("oot", oot)]}
    pd_sc = {k: Scorecard.pd_from_score(v) for k, v in s.items()}

    # 3) Challenger
    xm, cols = train_challenger(train, test, seed)
    pd_xgb = {k: xm.predict_proba(xgb_matrix(d, cols))[:, 1] for k, d in [("test", test), ("oot", oot)]}

    metrics = {
        "scorecard": {k: ev.discrimination(d["default_12m"], pd_sc[k]) for k, d in [("train", train), ("test", test), ("oot", oot)]},
        "xgboost_challenger": {k: ev.discrimination(d["default_12m"], pd_xgb[k]) for k, d in [("test", test), ("oot", oot)]},
    }
    stability = {"score_psi_dev_vs_oot": ev.psi(s["train"], s["oot"])}
    csi = ev.csi(binner, sc.features, train, oot)

    # 4) Credit policy: choose cut-off on the dev TEST set, report on OOT (no peeking)
    curve_test = ev.cutoff_curve(test, s["test"])
    cutoff = int(curve_test.loc[curve_test["profit"].idxmax(), "cutoff"])
    policies = pd.DataFrame([
        ev.policy_summary(oot, np.ones(len(oot), bool), "Approve all"),
        ev.policy_summary(oot, ev.rule_policy(oot).to_numpy(), "Knock-out rules (DPD/FOIR/enquiries)"),
        ev.policy_summary(oot, s["oot"] >= cutoff, f"Scorecard, cut-off {cutoff}"),
    ])
    # Same approval rate as the rules, chosen by score instead: pure apples-to-apples comparison
    rule_rate = ev.rule_policy(oot).mean()
    same_rate_cut = np.quantile(s["oot"], 1 - rule_rate)
    policies.loc[len(policies)] = ev.policy_summary(oot, s["oot"] >= same_rate_cut,
                                                    f"Scorecard at rules' approval rate ({rule_rate:.0%})")
    el_oot = ev.expected_loss(oot, pd_sc["oot"])

    # 5) Save artifacts
    MODELS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    (MODELS / "scorecard.json").write_text(sc.to_json())
    xm.save_model(MODELS / "xgb_challenger.json")
    (MODELS / "xgb_columns.json").write_text(json.dumps(cols))
    summary = {"metrics": metrics, "stability": stability, "cutoff": cutoff, "features": sc.features,
               "policies": policies.to_dict("records"),
               "oot_expected_loss_cr": round(float(el_oot.sum()) / 1e7, 2),
               "oot_actual_loss_cr": round(float((oot["loan_amount"] * ev.EAD_SHARE * ev.LGD * oot["default_12m"]).sum()) / 1e7, 2)}
    (MODELS / "summary.json").write_text(json.dumps(summary, indent=2))
    sc.table().to_csv(MODELS / "scorecard_points.csv", index=False)

    _figures(oot, s["oot"], pd_sc["oot"], pd_xgb["oot"], ev.cutoff_curve(oot, s["oot"]), cutoff)
    _report(summary, iv, sc, csi, ev.gains_table(oot["default_12m"], s["oot"]), policies, len(train), len(test), len(oot))
    return {"summary": summary, "scorecard": sc, "binner": binner, "iv": iv, "csi": csi, "policies": policies}


def _figures(oot, score, pd_sc, pd_xgb, curve, cutoff):
    y = oot["default_12m"].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for p, name in [(pd_sc, "Scorecard"), (pd_xgb, "XGBoost challenger")]:
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=name)
    ax[0].plot([0, 1], [0, 1], ls=":", c="grey")
    ax[0].set(title="ROC, out-of-time sample", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend()
    bins = np.linspace(score.min(), score.max(), 40)
    ax[1].hist(score[y == 0], bins, alpha=0.6, density=True, label="Good")
    ax[1].hist(score[y == 1], bins, alpha=0.6, density=True, label="Default")
    ax[1].axvline(cutoff, c="k", ls="--", label=f"Cut-off {cutoff}")
    ax[1].set(title="Score distribution (OOT)", xlabel="Score")
    ax[1].legend()
    ax[2].plot(curve["approval_rate"] * 100, curve["profit"] / 1e7)
    ax[2].axvline((score >= cutoff).mean() * 100, c="k", ls="--")
    ax[2].set(title="Portfolio profit vs approval rate (OOT)", xlabel="Approval rate %", ylabel="Profit (₹ crore)")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "model_performance.png", dpi=120)
    plt.close(fig)


def _report(summary, iv, sc, csi, gains, policies, n_train, n_test, n_oot):
    m = summary["metrics"]
    rows = [{"model": "Scorecard", "sample": k, **v} for k, v in m["scorecard"].items()] + \
           [{"model": "XGBoost (monotone)", "sample": k, **v} for k, v in m["xgboost_challenger"].items()]
    text = f"""# Personal-loan application scorecard: model report

*Generated by `python -m credit.train`. Development = Jan 2023 to Jun 2024 applications
(train {n_train:,} / test {n_test:,}); out-of-time (OOT) = Jul to Dec 2024 ({n_oot:,}).
Target = 90+ DPD within 12 months.*

![performance](figures/model_performance.png)

## 1. Discrimination and calibration
{md_table(pd.DataFrame(rows))}

The scorecard is the **champion** because every point is explainable to customers and to the regulator. The
monotone-constrained XGBoost is the **challenger**, used to check how much accuracy explainability costs.

## 2. Stability
Score PSI (development vs OOT): **{summary['stability']['score_psi_dev_vs_oot']}** (<0.1 stable, 0.1 to 0.25 monitor, >0.25 redevelop).

{md_table(csi)}

## 3. Credit policy on the OOT sample
Cut-off **{summary['cutoff']}** was chosen to maximise profit on the development test set, then applied unchanged to OOT.

{md_table(policies, "{:,.3f}")}

Expected loss (PD × LGD × EAD) on OOT: ₹{summary['oot_expected_loss_cr']} cr vs actual ₹{summary['oot_actual_loss_cr']} cr.

## 4. Gains table (OOT, riskiest decile first)
{md_table(gains)}

## 5. Information value (all candidate features, train sample)
{md_table(iv)}

## 6. Final scorecard
{md_table(sc.table(), "{:,.3f}")}
"""
    (REPORTS / "model_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    out = run()
    print(json.dumps(out["summary"]["metrics"], indent=2))
    print(out["policies"].to_string(index=False))
    print("features:", out["summary"]["features"])
    print("PSI:", out["summary"]["stability"])
