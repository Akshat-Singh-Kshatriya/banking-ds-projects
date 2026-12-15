"""Customer 360 dashboard for relationship managers.  Run:  streamlit run app.py"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from c360.generate import generate
from c360.pipeline import DATA, MODELS, PRODUCT_VALUE, run

st.set_page_config(page_title="Customer 360 · Next Best Action", layout="wide")
inr = lambda v: f"₹{v:,.0f}"
ACTION_LABEL = {"fd": "Fixed deposit", "credit_card": "Credit card", "personal_loan": "Personal loan",
                "retention": "Retention call"}


@st.cache_data(show_spinner="Building customer base and training models (first run only)…")
def load():
    if not (DATA / "scored.csv").exists():
        DATA.mkdir(exist_ok=True)
        c, h = generate()
        c.to_csv(DATA / "customers.csv", index=False)
        h.to_csv(DATA / "monthly_history.csv", index=False)
        run()
    scored = pd.read_csv(DATA / "scored.csv")
    hist = pd.read_csv(DATA / "monthly_history.csv")
    meta = json.loads((MODELS / "metrics.json").read_text())
    return scored, hist, meta


df, hist, meta = load()


@st.cache_data(show_spinner="Running digital analytics on PostgreSQL…")
def load_digital():
    from c360.digital import run as run_digital, run_all_queries
    summary = MODELS / "digital_summary.json"
    if not summary.exists():
        res = run_digital()
        summary.write_text(json.dumps({"headline": res["headline"], "ab_test": res["ab"]}, default=str))
    q = run_all_queries()
    for d in q.values():   # Postgres numerics arrive as Decimal
        for c in d.columns:
            if d[c].dtype == object:
                try:
                    d[c] = pd.to_numeric(d[c])
                except (ValueError, TypeError):
                    pass
    return q, json.loads(summary.read_text())

st.sidebar.title("Customer 360")
page = st.sidebar.radio("View", ["RM call list", "Customer 360", "Segments", "Campaign simulator", "Model quality",
                                 "Digital loan funnel", "App adoption", "A/B test", "SQL analytics"])
branches = st.sidebar.multiselect("Branch", sorted(df["branch"].unique()))
view = df[df["branch"].isin(branches)] if branches else df

# ------------------------------------------------------------------
if page == "RM call list":
    st.header("Today's call list")
    st.caption("Ranked by expected annual value to the bank = P(conversion) × product value. "
               "Customers on DND, ineligible, or at churn risk are never pitched a product.")
    rms = sorted(view["rm_id"].unique())
    rm = st.selectbox("Relationship manager", ["All"] + rms)
    v = view if rm == "All" else view[view["rm_id"] == rm]
    actionable = v[~v["action"].str.startswith("none")]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers in book", f"{len(v):,}")
    c2.metric("Worth calling", f"{len(actionable):,}")
    c3.metric("Expected value of list", inr(actionable["expected_value"].sum()))
    c4.metric("Retention calls", int((actionable["action"] == "retention").sum()))

    top_n = st.slider("Calls you can make", 5, 100, 25)
    calls = actionable.sort_values("expected_value", ascending=False).head(top_n)
    st.dataframe(
        calls.assign(offer=calls["action"].map(ACTION_LABEL))[
            ["customer_code", "branch", "rm_id", "segment", "offer", "expected_value", "reasons"]],
        hide_index=True, width="stretch",
        column_config={"expected_value": st.column_config.NumberColumn("Expected value (₹)", format="₹%d"),
                       "reasons": st.column_config.TextColumn("Talking points", width="large")})
    st.download_button("Download call list (CSV)", calls.to_csv(index=False), "call_list.csv")

    mix = actionable["action"].map(ACTION_LABEL).value_counts().rename_axis("offer").reset_index()
    st.plotly_chart(px.bar(mix, x="offer", y="count", title="Recommended actions"), width="stretch")

# ------------------------------------------------------------------
elif page == "Customer 360":
    st.header("Customer 360")
    code = st.selectbox("Customer", view.sort_values("expected_value", ascending=False)["customer_code"])
    r = df[df["customer_code"] == code].iloc[0]
    a, b, c = st.columns([1.2, 1, 1])
    with a:
        st.subheader(code)
        st.write(f"**{r['occupation']}**, age {r['age']} · {r['city_tier']} · {r['branch']} ({r['rm_id']})")
        st.write(f"Customer for {r['tenure_months'] // 12} y {r['tenure_months'] % 12} m · segment **{r['segment']}** · RFM **{r['RFM']}**")
        held = [n for n, col in [("Savings", None), ("FD", "has_fd"), ("Credit card", "has_credit_card"),
                                 ("Personal loan", "has_personal_loan"), ("Home loan", "has_home_loan"),
                                 ("Mutual fund", "has_mutual_fund"), ("Insurance", "has_insurance")]
                if col is None or r[col]]
        st.write("Holds: " + ", ".join(held))
        if r["do_not_contact"]:
            st.warning("Customer has opted out of marketing calls (DND).")
    with b:
        st.metric("Monthly income", inr(r["monthly_income"]))
        st.metric("Average balance", inr(r["avg_balance"]), f"{100 * (r['balance_trend_3m'] - 1):+.0f}% in 3 months")
        st.metric("Digital logins / 30d", int(r["digital_logins_30d"]))
    with c:
        st.metric("Churn risk (90 days)", f"{100 * r['p_churn']:.0f}%")
        st.metric("Txns / 90d", int(r["txn_count_90d"]))
        st.metric("Complaints / 90d", int(r["complaints_90d"]))

    st.subheader("Next best action")
    if r["action"].startswith("none"):
        st.info(f"No call recommended: {r['action'][6:-1]}.")
    else:
        st.success(f"**{ACTION_LABEL[r['action']]}** · expected value {inr(r['expected_value'])}")
        for reason in str(r["reasons"]).split(" · "):
            st.write("• " + reason)

    p = pd.DataFrame({"product": [ACTION_LABEL[k] for k in PRODUCT_VALUE] + ["Churn"],
                      "probability": [r[f"p_{k}"] for k in PRODUCT_VALUE] + [r["p_churn"]]})
    h = hist[hist["customer_id"] == r["customer_id"]]
    l, rt = st.columns(2)
    l.plotly_chart(px.bar(p, x="probability", y="product", orientation="h", range_x=[0, max(0.3, p["probability"].max())],
                          title="Model scores (next 90 days)"), width="stretch")
    rt.plotly_chart(px.line(h, x="month", y=["end_balance", "credits", "debits"], markers=True,
                            title="12-month account history (₹)"), width="stretch")

# ------------------------------------------------------------------
elif page == "Segments":
    st.header("Customer segments")
    seg = view.groupby("segment").agg(customers=("customer_id", "size"), median_balance=("avg_balance", "median"),
                                      median_income=("monthly_income", "median"), avg_products=("n_products", "mean"),
                                      digital_logins=("digital_logins_30d", "mean"), churn_risk=("p_churn", "mean"),
                                      value_to_capture=("expected_value", "sum")).round(2).reset_index()
    st.dataframe(seg, hide_index=True, width="stretch",
                 column_config={"median_balance": st.column_config.NumberColumn(format="₹%d"),
                                "median_income": st.column_config.NumberColumn(format="₹%d"),
                                "value_to_capture": st.column_config.NumberColumn(format="₹%d"),
                                "churn_risk": st.column_config.ProgressColumn(min_value=0, max_value=1)})
    st.plotly_chart(px.scatter(view.sample(min(2000, len(view)), random_state=0), x="monthly_income", y="avg_balance",
                               color="segment", log_x=True, log_y=True, opacity=0.6, hover_data=["customer_code"],
                               title="Income vs balance by segment"), width="stretch")
    rfm_grid = view.groupby(["R", "F"]).size().reset_index(name="customers")
    st.plotly_chart(px.density_heatmap(rfm_grid, x="F", y="R", z="customers", title="RFM: recency × frequency (5 = best)"),
                    width="stretch")

# ------------------------------------------------------------------
elif page == "Campaign simulator":
    st.header("Campaign simulator")
    st.caption("Uses the held-out test customers (never seen in training) and their *actual* outcomes, "
               "so the uplift shown is honest, not the model grading its own homework.")
    prod = st.selectbox("Product", list(PRODUCT_VALUE), format_func=ACTION_LABEL.get)
    hold = {"fd": "has_fd", "credit_card": "has_credit_card", "personal_loan": "has_personal_loan"}[prod]
    pool = df[df["in_test_set"] & (df[hold] == 0) & ~df["do_not_contact"].astype(bool)]
    budget = st.slider("Customers to contact", 50, len(pool), min(300, len(pool)), step=50)
    cost = st.number_input("Cost per contact (₹)", 0, 500, 40)

    y = pool[f"y_{prod}"].astype(int)
    targeted = pool.sort_values(f"p_{prod}", ascending=False).head(budget)
    conv_model = int(targeted[f"y_{prod}"].sum())
    conv_random = y.mean() * budget
    val = PRODUCT_VALUE[prod]
    c1, c2, c3 = st.columns(3)
    c1.metric("Conversions: model-ranked", conv_model, f"{conv_model - conv_random:+.0f} vs random")
    c2.metric("Conversions: random list", f"{conv_random:.0f}")
    c3.metric("Net revenue uplift", inr((conv_model - conv_random) * val),
              f"ROI {((conv_model * val) - budget * cost) / max(budget * cost, 1):.1f}×")

    ranks = pool.sort_values(f"p_{prod}", ascending=False)[f"y_{prod}"].astype(int).cumsum().to_numpy()
    xs = np.arange(1, len(pool) + 1)
    gain = pd.DataFrame({"contacted": xs, "Model": ranks, "Random": xs * y.mean()})
    st.plotly_chart(px.line(gain, x="contacted", y=["Model", "Random"], title="Cumulative conversions (gain chart)")
                    .add_vline(x=budget, line_dash="dot"), width="stretch")

# ------------------------------------------------------------------
elif page == "Digital loan funnel":
    q, s = load_digital()
    h = s["headline"]
    st.header("Digital personal-loan journey")
    c = st.columns(4)
    c[0].metric("Journeys started", f"{h['journeys']:,}")
    c[1].metric("Reach disbursal", f"{h['end_to_end_conversion_pct']}%")
    c[2].metric("Biggest leak", h["biggest_leak_step"].replace("_", " "))
    c[3].metric("Value lost there", f"₹{h['biggest_leak_cr']} cr")
    f = q["loan_funnel"]
    st.plotly_chart(px.funnel(f, x="journeys", y="step", title="Journeys reaching each step"), width="stretch")
    left, right = st.columns(2)
    k = q["kyc_dropoff_by_segment"]
    left.plotly_chart(px.bar(k, x="city_tier", y="kyc_pass_pct", color="device", barmode="group",
                             title="KYC pass rate (%): web and Tier-2 struggle"), width="stretch")
    e = q["esign_trend_by_device"]
    right.plotly_chart(px.line(e, x="month", y="esign_pct", color="device", markers=True,
                               title="E-sign success (%) by month: spot the broken iOS release"), width="stretch")
    st.subheader("Where the money leaks")
    st.dataframe(q["biggest_leak_value"], hide_index=True, width="stretch")
    st.subheader("Which channel converts")
    st.dataframe(q["funnel_by_source"], hide_index=True, width="stretch")

# ------------------------------------------------------------------
elif page == "App adoption":
    q, s = load_digital()
    h = s["headline"]
    st.header("Mobile app adoption and retention")
    mau = q["monthly_active_users"]
    c = st.columns(3)
    c[0].metric("Registered users", f"{int(mau.registered_to_date.iloc[-1]):,}")
    c[1].metric("Monthly active (last month)", f"{int(mau.mau.iloc[-1]):,}",
                f"{mau.mau_growth_pct.iloc[-1]}% vs previous month")
    c[2].metric("Month-1 retention", f"{h['m1_retention_after_redesign']}%",
                f"{h['m1_retention_after_redesign'] - h['m1_retention_before_redesign']:+.1f} pp after onboarding redesign")
    st.plotly_chart(px.bar(mau, x="month", y=["registered_to_date", "mau"], barmode="group",
                           title="Registered vs monthly active users"), width="stretch")
    coh = q["cohort_retention"].set_index("cohort")[["m1_pct", "m2_pct", "m3_pct", "m6_pct"]]
    st.plotly_chart(px.imshow(coh, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                              labels={"x": "months since registration", "y": "registration cohort", "color": "% active"},
                              title="Cohort retention (%): blank = not enough months observed yet"), width="stretch")
    st.subheader("Who is not on the app yet")
    st.dataframe(q["digital_adoption_by_segment"], hide_index=True, width="stretch")
    st.subheader("Top branch-dependent customers to move to the app")
    st.dataframe(q["digital_migration_targets"], hide_index=True, width="stretch")

# ------------------------------------------------------------------
elif page == "A/B test":
    from c360.experiment import required_sample_size
    q, s = load_digital()
    ab = s["ab_test"]
    d, comp = ab["disbursed"], ab["complained"]
    st.header("A/B test: personalised pre-approved loan banner vs generic banner")
    st.success(ab["decision"])
    c = st.columns(4)
    c[0].metric("Disbursal: control", f"{100 * d['control_rate']:.2f}%")
    c[1].metric("Disbursal: treatment", f"{100 * d['treatment_rate']:.2f}%", f"{d['rel_lift']:+.0%}")
    c[2].metric("95% CI (pp)", f"{100 * d['ci95_low']:.2f} to {100 * d['ci95_high']:.2f}")
    c[3].metric("Complaints (guardrail)", f"{100 * comp['treatment_rate']:.2f}%",
                f"{100 * comp['abs_lift']:+.2f} pp, p = {comp['p_value']:.2f}", delta_color="inverse")
    st.dataframe(q["ab_test_readout"], hide_index=True, width="stretch")
    seg = pd.DataFrame(ab["by_engagement"])
    st.plotly_chart(px.bar(seg.melt(id_vars="engagement", value_vars=["control_rate", "treatment_rate"], var_name="variant"),
                           x="engagement", y="value", color="variant", barmode="group",
                           title="Disbursal rate by engagement: the lift comes from engaged users"), width="stretch")
    i = ab["impact"]
    st.markdown(f"**₹ impact (per 40,000 users):** about **{i['incremental_loans_per_40k_users']}** extra loans "
                f"(95% CI {i['ci_low_loans']}–{i['ci_high_loans']}), ≈ ₹{i['incremental_disbursal_cr']} cr disbursed, "
                f"≈ ₹{i['incremental_net_revenue_cr']} cr first-year net revenue at a 4% net margin.")
    st.markdown(f"**Checks:** sample-ratio mismatch p = {ab['srm']['p_value']} "
                f"({'OK' if ab['srm']['ok'] else 'FAILED'}); planned {ab['planning']['users_per_group_for_0.5pp_lift']:,} "
                f"users per group for a 0.5 pp lift, ran {ab['planning']['users_per_group_actual']:,}.")
    st.subheader("Plan your next test")
    a, b = st.columns(2)
    base = a.number_input("Baseline conversion (%)", 0.1, 50.0, round(100 * d["control_rate"], 2), 0.1)
    mde = b.number_input("Smallest lift worth detecting (percentage points)", 0.05, 10.0, 0.5, 0.05)
    n = required_sample_size(base / 100, mde / 100)
    st.info(f"You need **{n:,} users per group** ({2 * n:,} total) for 80% power at 5% significance.")

# ------------------------------------------------------------------
elif page == "SQL analytics":
    from c360.db import named_queries, run_query
    st.header("Analytics on PostgreSQL")
    files = {"Customers & products": "03_analysis.sql", "Digital channels": "05_digital_analysis.sql"}
    area = st.radio("Area", list(files), horizontal=True)
    qs = named_queries(file=files[area])
    name = st.selectbox("Business question", list(qs), format_func=lambda n: n.replace("_", " ").capitalize())
    st.code(qs[name], language="sql")
    st.dataframe(run_query(name, file=files[area]), hide_index=True, width="stretch")

# ------------------------------------------------------------------
else:
    st.header("Model quality (held-out test set)")
    m = pd.DataFrame(meta["metrics"]).T.reset_index(names="model")
    st.dataframe(m, hide_index=True, width="stretch")
    st.caption("ROC-AUC: ranking quality (0.5 = coin flip). PR-AUC matters more for rare events. "
               "Lift@10%: how many times more buyers are in the top 10% than in a random 10%.")
    which = st.selectbox("Drivers for", list(meta["importances"]))
    imp = pd.Series(meta["importances"][which]).sort_values().rename_axis("feature").reset_index(name="importance")
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                           title=f"Top drivers: {which} (permutation importance)"), width="stretch")
