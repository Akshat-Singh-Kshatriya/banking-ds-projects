"""Retention campaign planner for the Head of Cards.  Run:  streamlit run app.py"""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from churn.config import DASHBOARD, IDR_PER_INR, MODELS
from churn.economics import policy, retention_economics
from churn.pipeline import run

st.set_page_config(page_title="Card churn · Retention planner", layout="wide")
lakh = lambda idr: f"₹{idr / IDR_PER_INR / 1e5:,.1f} lakh"


@st.cache_data(show_spinner="Running the pipeline (first run only)…")
def load():
    if not (DASHBOARD / "customer_scores.csv").exists():
        run()
    scored = pd.read_csv(DASHBOARD / "customer_scores.csv")
    return scored, json.loads((MODELS / "metrics.json").read_text())


scored, m = load()
st.title("Credit card renewal: who will lapse, and who is worth saving?")
st.caption(f"{m['population']['renewal_due_customers']:,} customers due for renewal "
           f"(Jan 2024 – Aug 2025) · lapse rate {m['population']['lapse_rate']:.0%} · "
           f"model AUC {m['models']['xgboost_5fold_cv']['auc_mean']} (5-fold CV) · "
           f"₹1 = IDR {IDR_PER_INR}")

with st.sidebar:
    st.header("Stress-test the assumptions")
    save_mult = st.slider("Offer save rate vs base case", 0.25, 2.0, 1.0, 0.05)
    inc_mult = st.slider("Offer incentive cost vs base case", 0.25, 2.0, 1.0, 0.05)

plan = retention_economics(scored, save_mult=save_mult, incentive_mult=inc_mult)
opt = policy(plan, plan["target"])
n = opt["customers_targeted"]
risk = policy(plan, plan["p_attrition"].rank(ascending=False, method="first") <= n)

c = st.columns(4)
c[0].metric("Customers to target", f"{n:,}", f"{n / len(plan):.0%} of renewal-due")
c[1].metric("Net value", lakh(opt["net_value_idr"]))
c[2].metric("ROI", f"{opt['saved_value_idr'] / max(opt['offer_cost_idr'], 1):.1f}x")
c[3].metric("vs targeting by risk only", lakh(risk["net_value_idr"]),
            f"{opt['net_value_idr'] / max(risk['net_value_idr'], 1):.1f}x better (value-based)",
            delta_color="off")

left, right = st.columns(2)
ranked = plan.sort_values("best_ev_idr", ascending=False).reset_index(drop=True)
ranked["pct_targeted"] = (ranked.index + 1) / len(ranked) * 100
ranked["cum_net_value_lakh"] = ranked["best_ev_idr"].cumsum() / IDR_PER_INR / 1e5
left.plotly_chart(px.line(ranked, x="pct_targeted", y="cum_net_value_lakh",
                          labels={"pct_targeted": "% of customers targeted (by expected value)",
                                  "cum_net_value_lakh": "Cumulative net value (₹ lakh)"},
                          title="How deep should the campaign go?"), width="stretch")
mix = plan[plan["target"]].groupby(["engagement_segment", "next_best_offer"]).size() \
    .rename("customers").reset_index()
right.plotly_chart(px.bar(mix, x="engagement_segment", y="customers", color="next_best_offer",
                          title="Next-best offer by segment"), width="stretch")

st.subheader("Call list: highest expected value first")
show = ranked[ranked["target"]].head(200).assign(
    renewal_due=lambda d: pd.to_datetime(d["renewal_due_date"]).dt.strftime("%b %Y"),
    risk=lambda d: (d["p_attrition"] * 100).round(0),
    clv_inr=lambda d: (d["clv_idr"] / IDR_PER_INR).round(0),
    expected_value_inr=lambda d: (d["best_ev_idr"] / IDR_PER_INR).round(0))
st.dataframe(show[["customer_id", "engagement_segment", "renewal_due", "risk", "clv_inr",
                   "next_best_offer", "expected_value_inr"]],
             width="stretch", hide_index=True)
