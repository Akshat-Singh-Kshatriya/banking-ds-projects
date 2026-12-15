# Credit card churn & retention economics: SQL · XGBoost · SHAP · CLV · next-best-offer

Tells a card business **which customers will let their card lapse at renewal, how much that is worth, and whom to
save with which offer**. Targeting is ranked by **expected value**, not by risk. Unlike projects 1–3, this one uses
**real public data**: 11,314 credit-card customers of an Indonesian bank, published on Zenodo in Oct 2025.

## Results

| Question | Finding |
|---|---|
| How big is the problem? | **4,333** customers had a card due for renewal (Jan 2024 – Aug 2025); **66%** let it lapse |
| Can we see it coming? | Yes, from 2023 behaviour alone: XGBoost **AUC 0.885 ± 0.004** (5-fold CV), Gini 0.77, KS 0.64 |
| What drives lapse? | Falling usage. Transactions down **>50%** → **88%** lapse; up >20% → **49%**. Low credit limits add risk |
| How much is at risk? | **₹2.57 cr** of lifetime value. The top 20% of customers hold **76%** of it |
| Should we save everyone? | No. **26%** of high-risk customers are loss-making; dormant customers lapse at 98% but are worth ~₹780 each |
| Whom should we target? | **1,710 customers (39%)**, ranked by expected value: **₹31.5 lakh net, 5.3x ROI** |
| Why not target the riskiest? | Risk-only targeting of the same 1,710 customers earns **₹12.4 lakh**; value-based targeting earns **2.5x more** |
| What if our assumptions are wrong? | Net value stays positive in all **25 stress scenarios**: ₹12.3–54.8 lakh |

Amounts are converted from IDR at 190 IDR = ₹1. Full tables are in `reports/results.md`, generated on every run.

![lapse by trend](reports/figures/01_lapse_by_trx_trend.png)
![gains](reports/figures/03_gains.png)

The gains chart is the key insight: ranking by risk captures lapsers well, but captures **value no better than random**
in the top 40%, because the riskiest customers are mostly dormant and low-value.

![targeting depth](reports/figures/06_targeting_depth.png)

| Policy | Customers | Offer cost | Value saved | Net value |
|---|---|---|---|---|
| **Expected-value targeting** | 1,710 | ₹7.3 lakh | ₹38.7 lakh | **₹31.5 lakh (5.3x ROI)** |
| Risk-only, same size | 1,710 | ₹3.7 lakh | ₹16.2 lakh | ₹12.4 lakh |
| Everyone | 4,333 | ₹19.0 lakh | ₹41.7 lakh | ₹22.7 lakh |

**Next-best offer by segment:**
- **Stable** customers (891) get a credit-limit increase.
- **Declining** customers (685) get spend-based cashback.
- **Dormant** customers (134) get an annual-fee waiver, but only where their CLV justifies it.

## Data audit: the published label is wrong (`sql/01_label_audit.sql`)

| Card status | Source `Churn` | Customers | Avg 2025 transactions |
|---|---|---|---|
| All cards expired by Aug 2025 | 0 | 3,162 | 1.9 |
| Card valid after Aug 2025 | 1 | 8,152 | 58.1 |

- **The label is inverted:** `Churn = 1` means *retained*.
- **It's an exact function of card expiry.** A model given expiry dates, card counts, 2024–25 transactions or recency scores close to 100% while predicting nothing.
- **How this project handles it:**
  - Target = `1 − Churn`.
  - Population = customers on book at Dec 2023 with a card due for renewal in the window.
  - **Features are frozen at Dec 2023;** the outcome is observed over the next 20 months.
  - Leaky columns are listed in `churn/config.py`, and a test fails if any of them reaches the feature table.

## Architecture

```
Zenodo CSV (MD5-checked) ──► DuckDB raw_customers
   ├─► sql/01_label_audit.sql     label vs card expiry
   ├─► sql/02_features.sql        renewal-due population, tenure, usage trend, segments (CTEs, CASE)
   │
churn/model.py      logistic regression vs XGBoost · 70/30 hold-out · 5-fold CV · TreeSHAP drivers
churn/economics.py  CLV → expected value per offer (with deadweight cost) → best offer → target if EV > 0
   ├─► sql/03_gains_table.sql     NTILE risk deciles, cumulative capture (window functions)
   ├─► sql/04_targeting_roi.sql   cumulative net value / ROI by targeting depth
churn/pipeline.py   → models/metrics.json · reports/results.md · reports/figures · data/dashboard/*.csv
app.py (Streamlit)  campaign planner: stress-test sliders, targeting curve, offer mix, call list
```

## Key design decisions (what interviewers probe)
- **Churn definition:** the card was not renewed at expiry. Only customers whose card came up for renewal could lapse, so only they are scored.
- **Leakage:** the feature table is built *only* from information available at Dec 2023. Card counts are excluded because they rise when a card is renewed.
- **Validation:** the data is one snapshot per customer, so there's no true out-of-time sample. The project uses a temporal feature cut-off plus 5-fold CV, and states that limit openly.
- **Lift is only 1.5x** because the base rate is 66% (the maximum possible lift is 1/0.66). Gini, KS and capture are the more useful measures here.
- **CLV** = (1.5% interchange + 21% APR on 30% revolving − ₹1,050 cost to serve), discounted over 3 years. Spend = 2022–23 average transactions × average ticket.
- **Expected value of an offer** = P(lapse) × save rate × CLV − contact cost − incentive × P(renews). The incentive is paid to customers who would have renewed anyway, so blanket campaigns lose money at the margin.
- **Save rates (4–20%) are assumptions,** so they are stress-tested 0.5x–1.5x. Next step: a randomised pilot, then an **uplift model**.

## Run it
```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt
python -m churn.data         # downloads + verifies the CSV (already included), prints the label audit
python -m churn.pipeline     # models, economics, figures, reports/results.md, dashboard CSVs
pytest                       # 10 tests: metrics, economics, label audit, leakage guard, sanity of results
streamlit run app.py
```
No database server needed: SQL runs on DuckDB (in-process), and the queries are portable to PostgreSQL.

## Limitations
- **One-row-per-customer data:** no time-stamped transactions or true out-of-time test.
- **Real or synthetic?** The publisher does not say, so treat the ₹ figures as a demonstration of method.
- **Revenue and offer assumptions** are Indonesian-market estimates (e.g. Bank Indonesia's 1.75% monthly interest cap). All of them are in `churn/config.py`.

*Data: Palembangan, R. P. (2025). Dataset Customer Churn PT XYZ (v1.0). Zenodo. https://doi.org/10.5281/zenodo.17276615 (CC-BY 4.0)*
