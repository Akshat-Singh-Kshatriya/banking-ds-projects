"""End-to-end run: SQL features -> models -> SHAP -> CLV -> offers -> stress test -> reports.

Run:  python -m churn.pipeline
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from churn import charts
from churn.config import (ASSUMPTIONS, DASHBOARD, FEATS, FIGURES, IDR_PER_INR, MODELS, REPORTS,
                          SEED, SQL)
from churn.data import build_features, connect, label_audit
from churn.economics import clv, policy, retention_economics, sensitivity
from churn.model import make_logistic, make_xgboost, metrics, shap_contributions


def lakh(idr: float) -> str:
    return f"₹{idr / IDR_PER_INR / 1e5:,.1f} lakh"


def crore(idr: float) -> str:
    return f"₹{idr / IDR_PER_INR / 1e7:,.2f} cr"


def run() -> dict:
    for d in (DASHBOARD, MODELS, REPORTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    con = connect()
    audit = label_audit(con)
    df = build_features(con)
    X, y = df[FEATS], df["attrited"].astype(int)

    # ---- Models: 70/30 hold-out comparison ---------------------------------
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    lr, xg = make_logistic().fit(Xtr, ytr), make_xgboost().fit(Xtr, ytr)
    p_lr, p_xg = lr.predict_proba(Xte)[:, 1], xg.predict_proba(Xte)[:, 1]
    models = {"logistic_regression": metrics(yte, p_lr), "xgboost": metrics(yte, p_xg)}

    # ---- 5-fold CV: stability + out-of-fold scores for the economics -------
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_xgboost(), X, y, cv=cv, method="predict_proba")[:, 1]
    folds = [roc_auc_score(y.iloc[te], oof[te]) for _, te in cv.split(X, y)]
    models["xgboost_5fold_cv"] = {"auc_mean": round(float(np.mean(folds)), 3),
                                  "auc_std": round(float(np.std(folds)), 3), **metrics(y, oof)}
    xg.named_steps["clf"].get_booster().save_model(MODELS / "churn_xgb.json")

    # ---- Drivers ------------------------------------------------------------
    lr_coef = pd.Series(lr.named_steps["clf"].coef_[0],
                        index=lr.named_steps["pre"].get_feature_names_out()).sort_values()
    shap = shap_contributions(xg, Xte)
    shap_imp = shap.abs().mean().sort_values(ascending=False)

    # ---- Value + offers -----------------------------------------------------
    scored = df.copy()
    scored["p_attrition"] = oof
    scored["clv_idr"] = clv(scored["est_annual_spend"])
    scored["value_at_risk_idr"] = scored["p_attrition"] * scored["clv_idr"].clip(lower=0)
    scored = retention_economics(scored)

    con.register("scored", scored)
    gains = con.execute((SQL / "03_gains_table.sql").read_text()).df()
    roi = con.execute((SQL / "04_targeting_roi.sql").read_text()).df()

    ev_opt = policy(scored, scored["target"])
    n = ev_opt["customers_targeted"]
    risk_only = policy(scored, scored["p_attrition"].rank(ascending=False, method="first") <= n)
    blanket = policy(scored, np.ones(len(scored), bool))
    sens = sensitivity(scored)

    neg = scored["clv_idr"] <= 0
    var_sorted = scored["value_at_risk_idr"].sort_values(ascending=False)
    seg = (scored.groupby("engagement_segment")
           .agg(customers=("attrited", "size"), lapse_rate=("attrited", "mean"),
                median_clv_idr=("clv_idr", "median"), value_at_risk_idr=("value_at_risk_idr", "sum"),
                targeted=("target", "sum"))
           .reset_index())
    offer_mix = (scored[scored["target"]]
                 .groupby(["engagement_segment", "next_best_offer"]).size()
                 .rename("customers").reset_index())

    trend = charts.lapse_by_trend(df)
    charts.roc(yte, {"Logistic regression": p_lr, "XGBoost": p_xg})
    charts.gains(gains)
    charts.shap_importance(shap_imp)
    charts.shap_dependence(Xte["trx_change_pct"], shap["trx_change_pct"])
    charts.targeting_depth(roi)
    charts.sensitivity_heatmap(sens)

    summary = {
        "population": {"customers_in_file": int(audit["customers"].sum()),
                       "renewal_due_customers": len(df), "lapse_rate": round(float(y.mean()), 3)},
        "models": models,
        "drivers": {"shap_mean_abs": shap_imp.round(3).to_dict(),
                    "lapse_rate_by_trx_change": {str(k): round(float(v), 3)
                                                 for k, v in trend.items()}},
        "economics_idr": {
            "total_clv": float(scored["clv_idr"].clip(lower=0).sum()),
            "value_at_risk": float(scored["value_at_risk_idr"].sum()),
            "top20pct_share_of_value_at_risk": round(float(
                var_sorted.head(int(len(df) * 0.2)).sum() / var_sorted.sum()), 3),
            "share_negative_clv": round(float(neg.mean()), 3),
            "share_negative_clv_among_high_risk": round(float(
                neg[scored["p_attrition"] >= 0.5].mean()), 3),
            "policy_ev_optimal": ev_opt, "policy_risk_only_same_size": risk_only,
            "policy_blanket": blanket,
            "sensitivity_net_value_min": float(sens["net_value_idr"].min()),
            "sensitivity_net_value_max": float(sens["net_value_idr"].max()),
        },
        "assumptions": {**ASSUMPTIONS, "idr_per_inr": IDR_PER_INR},
    }

    # ---- Outputs ------------------------------------------------------------
    (MODELS / "metrics.json").write_text(json.dumps(summary, indent=2))
    scored.to_csv(DASHBOARD / "customer_scores.csv", index=False)
    gains.to_csv(DASHBOARD / "gains_table.csv", index=False)
    roi.to_csv(DASHBOARD / "targeting_roi_by_decile.csv", index=False)
    seg.to_csv(DASHBOARD / "segment_summary.csv", index=False)
    offer_mix.to_csv(DASHBOARD / "offer_mix.csv", index=False)
    sens.to_csv(DASHBOARD / "sensitivity.csv", index=False)
    write_report(summary, audit, gains, roi, seg, offer_mix, lr_coef)
    return summary


def write_report(s, audit, gains, roi, seg, offer_mix, lr_coef):
    m, e = s["models"], s["economics_idr"]
    opt, risk, blanket = e["policy_ev_optimal"], e["policy_risk_only_same_size"], e["policy_blanket"]
    roi_x = opt["saved_value_idr"] / opt["offer_cost_idr"]
    seg_r = seg.assign(lapse_rate=lambda d: (d["lapse_rate"] * 100).round(1),
                       median_clv_inr=lambda d: (d["median_clv_idr"] / IDR_PER_INR).round(0),
                       value_at_risk_inr_lakh=lambda d: (d["value_at_risk_idr"] / IDR_PER_INR / 1e5)
                       .round(1))[["engagement_segment", "customers", "lapse_rate",
                                   "median_clv_inr", "value_at_risk_inr_lakh", "targeted"]]
    g = gains.assign(attrition_rate=lambda d: (d["attrition_rate"] * 100).round(1),
                     cum_capture=lambda d: (d["cum_capture"] * 100).round(1),
                     cum_value_capture=lambda d: (d["cum_value_capture"] * 100).round(1),
                     lift=lambda d: d["lift"].round(2))[
        ["risk_decile", "customers", "attrition_rate", "lift", "cum_capture", "cum_value_capture"]]
    r = roi.assign(cum_net_value_inr_lakh=lambda d: (d["cum_net_value_idr"] / IDR_PER_INR / 1e5)
                   .round(1), cum_roi_multiple=lambda d: d["cum_roi_multiple"].round(2))[
        ["value_decile", "cum_customers_targeted", "avg_risk", "cum_net_value_inr_lakh",
         "cum_roi_multiple"]].round({"avg_risk": 3})
    md = f"""# Results (generated by `python -m churn.pipeline`)

Amounts converted from IDR at {IDR_PER_INR} IDR = ₹1.

## Label audit (`sql/01_label_audit.sql`)
{audit.to_markdown(index=False)}

## Models
| Model | AUC | Gini | KS | Top-decile lift |
|---|---|---|---|---|
| Logistic regression (30% hold-out) | {m['logistic_regression']['auc']} | {m['logistic_regression']['gini']} | {m['logistic_regression']['ks']} | {m['logistic_regression']['top_decile_lift']}x |
| XGBoost (30% hold-out) | {m['xgboost']['auc']} | {m['xgboost']['gini']} | {m['xgboost']['ks']} | {m['xgboost']['top_decile_lift']}x |
| XGBoost (5-fold CV) | {m['xgboost_5fold_cv']['auc_mean']} ± {m['xgboost_5fold_cv']['auc_std']} | {m['xgboost_5fold_cv']['gini']} | {m['xgboost_5fold_cv']['ks']} | {m['xgboost_5fold_cv']['top_decile_lift']}x |

Logistic regression coefficients (standardised):
{lr_coef.round(3).rename('coefficient').to_markdown()}

## Gains by risk decile (`sql/03_gains_table.sql`)
{g.to_markdown(index=False)}

## Value
- Total CLV of the renewal-due book: {crore(e['total_clv'])}; **value at risk: {crore(e['value_at_risk'])}**.
- Top 20% of customers hold {e['top20pct_share_of_value_at_risk']:.0%} of value at risk.
- {e['share_negative_clv']:.1%} of customers have negative CLV ({e['share_negative_clv_among_high_risk']:.1%} among high-risk).

{seg_r.to_markdown(index=False)}

## Targeting (`sql/04_targeting_roi.sql`, customers ranked by expected value)
{r.to_markdown(index=False)}

| Policy | Customers | Offer cost | Value saved | Net value |
|---|---|---|---|---|
| **EV-optimal** | {opt['customers_targeted']:,} | {lakh(opt['offer_cost_idr'])} | {lakh(opt['saved_value_idr'])} | **{lakh(opt['net_value_idr'])} ({roi_x:.1f}x ROI)** |
| Risk-only, same size | {risk['customers_targeted']:,} | {lakh(risk['offer_cost_idr'])} | {lakh(risk['saved_value_idr'])} | {lakh(risk['net_value_idr'])} |
| Blanket | {blanket['customers_targeted']:,} | {lakh(blanket['offer_cost_idr'])} | {lakh(blanket['saved_value_idr'])} | {lakh(blanket['net_value_idr'])} |

Offer mix:
{offer_mix.to_markdown(index=False)}

## Stress test
Net value across 25 scenarios (save rate and incentive cost each 0.5x to 1.5x):
{lakh(e['sensitivity_net_value_min'])} to {lakh(e['sensitivity_net_value_max'])}.
"""
    (REPORTS / "results.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    out = run()
    print(json.dumps({k: out[k] for k in ("population", "models")}, indent=2))
    print(f"Reports written to {REPORTS}")
