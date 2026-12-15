"""Credit decisioning dashboard.  Run:  streamlit run app.py   (after `python -m credit.train`)"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from credit import evaluate as ev
from credit.db import connect, query_df
from credit.scorecard import Scorecard
from credit.sql_reports import named_queries
from credit.train import MODELS, OOT_START, load_features, run

st.set_page_config(page_title="Credit Risk Scorecard", layout="wide")
inr = lambda v: f"₹{v:,.0f}"


@st.cache_resource(show_spinner="Training scorecard on Postgres features…")
def model():
    out = run()
    return out["scorecard"], out["summary"], out["csi"]


@st.cache_data
def data():
    return load_features()


sc, summary, csi = model()
df = data()
oot = df[df["application_date"] >= OOT_START].copy()
oot["score"] = sc.score(oot).to_numpy()
oot["pd"] = Scorecard.pd_from_score(oot["score"])

page = st.sidebar.radio("View", ["Loan decision", "Cut-off strategy", "Model monitoring", "Portfolio SQL"])

# ------------------------------------------------------------------
if page == "Loan decision":
    st.header("Loan application decision")
    st.caption(f"Approve if score ≥ {summary['cutoff']} (profit-maximising cut-off). Out-of-time applications, Jul to Dec 2024.")
    app_id = st.selectbox("Application", oot.sort_values("score")["applicant_id"])
    a = oot[oot["applicant_id"] == app_id].copy()

    st.subheader("What-if")
    c1, c2 = st.columns(2)
    amt = c1.slider("Loan amount (₹)", 50_000, 25_00_000, int(a["loan_amount"].iloc[0]), step=10_000)
    tenure = c2.select_slider("Tenure (months)", [12, 24, 36, 48, 60], int(a["tenure_months"].iloc[0]))
    r = a["interest_rate"].iloc[0] / 12
    new_emi = amt * r * (1 + r) ** tenure / ((1 + r) ** tenure - 1)
    old_emi = a["loan_amount"].iloc[0] * r * (1 + r) ** a["tenure_months"].iloc[0] / ((1 + r) ** a["tenure_months"].iloc[0] - 1)
    a["foir"] = a["foir"] + (new_emi - old_emi) / a["monthly_income"]
    a["loan_amount"], a["tenure_months"] = float(amt), tenure
    a["loan_to_income"] = amt / a["monthly_income"]

    score = int(sc.score(a).iloc[0])
    pd_ = float(Scorecard.pd_from_score(score))
    ok = score >= summary["cutoff"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score", score, f"{score - summary['cutoff']:+d} vs cut-off")
    m2.metric("Probability of default (12m)", f"{pd_:.1%}")
    m3.metric("Expected loss", inr(pd_ * ev.LGD * ev.EAD_SHARE * amt))
    m4.metric("FOIR", f"{a['foir'].iloc[0]:.0%}")
    (st.success if ok else st.error)(f"**{'APPROVE' if ok else 'DECLINE'}**: {'meets' if ok else 'below'} cut-off {summary['cutoff']}")
    if not ok:
        st.write("**Reasons (adverse action):**")
        for reason in sc.reason_codes(a)[0]:
            st.write("• " + reason)

    bd = sc.point_breakdown(a).T.reset_index()
    bd.columns = ["feature", "points"]
    bd["max_points"] = bd["feature"].map(lambda f: max(sc.points[f].values()))
    bd["value"] = bd["feature"].map(lambda f: a[f].iloc[0])
    st.dataframe(bd, hide_index=True, width="stretch")
    st.caption(f"Actual outcome (hidden at decision time): {'DEFAULTED' if a['default_12m'].iloc[0] else 'repaid'}")

# ------------------------------------------------------------------
elif page == "Cut-off strategy":
    st.header("Cut-off strategy (out-of-time sample)")
    curve = ev.cutoff_curve(oot, oot["score"].to_numpy())
    cut = st.slider("Score cut-off", int(curve["cutoff"].min()), int(curve["cutoff"].max()), summary["cutoff"])
    appr = oot["score"] >= cut
    s = ev.policy_summary(oot, appr.to_numpy(), "chosen")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Approval rate", f"{s['approval_rate']:.0%}")
    c2.metric("Bad rate of approved", f"{s['bad_rate_approved']:.2%}", f"{s['bad_rate_approved'] - oot['default_12m'].mean():+.2%} vs all")
    c3.metric("Profit", f"₹{s['profit_cr']} cr")
    c4.metric("Credit losses avoided", f"₹{s['losses_avoided_cr']} cr")
    st.plotly_chart(px.line(curve, x="approval_rate", y="profit", title="Profit (₹) vs approval rate",
                            labels={"approval_rate": "Approval rate", "profit": "Profit (₹)"})
                    .add_vline(x=s["approval_rate"], line_dash="dot"), width="stretch")
    st.subheader("Policy comparison")
    st.dataframe(pd.DataFrame(summary["policies"]), hide_index=True, width="stretch")
    st.caption(f"Assumptions: cost of funds {ev.COST_OF_FUNDS:.1%}, opex {ev.OPEX:.1%}, fee {ev.PROCESSING_FEE:.0%}, "
               f"LGD {ev.LGD:.0%}, EAD {ev.EAD_SHARE:.0%} of amount.")

# ------------------------------------------------------------------
elif page == "Model monitoring":
    st.header("Model monitoring")
    m = summary["metrics"]
    rows = [{"model": "Scorecard", "sample": k, **v} for k, v in m["scorecard"].items()] + \
           [{"model": "XGBoost challenger", "sample": k, **v} for k, v in m["xgboost_challenger"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.metric("Score PSI (development vs out-of-time)", summary["stability"]["score_psi_dev_vs_oot"],
              help="<0.10 stable · 0.10 to 0.25 monitor · >0.25 redevelop")
    st.subheader("Characteristic stability (CSI)")
    st.dataframe(csi, hide_index=True)
    st.subheader("Scorecard")
    st.dataframe(sc.table(), hide_index=True, width="stretch")

# ------------------------------------------------------------------
else:
    st.header("Portfolio analytics (live SQL on PostgreSQL)")
    qs = named_queries()
    name = st.selectbox("Query", list(qs))
    st.code(qs[name], language="sql")
    with connect() as conn:
        res = query_df(conn, qs[name])
    st.dataframe(res, hide_index=True, width="stretch")
    if name == "vintage_default_rate":
        st.plotly_chart(px.line(res, x="vintage", y=["default_rate_pct", "default_rate_3m_avg_pct"],
                                title="Default rate by vintage"), width="stretch")
