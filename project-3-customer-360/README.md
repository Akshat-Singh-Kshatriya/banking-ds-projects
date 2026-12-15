# Customer 360 & digital banking analytics: PostgreSQL · ML · A/B testing · funnel & cohort analysis

Gives every relationship manager (RM) a **ranked daily call list**: who to call, what to offer
(FD, credit card or personal loan, or a retention call), the **expected ₹ value**, and **talking points**.
It respects DND opt-outs, product eligibility rules and churn risk ("don't sell to someone about to leave").

Two halves, both on PostgreSQL:
1. **Next best action**: propensity and churn models decide whom each RM calls and with what offer.
2. **Digital channel analytics**: the digital personal-loan funnel, where and why customers drop out,
   mobile-app adoption and cohort retention, and an **A/B test** of a personalised pre-approved loan banner.

## Digital banking results (`python -m c360.digital` → `reports/digital_insights.md`)
| Question | Finding |
|---|---|
| How many digital loan journeys finish? | 6,000 journeys, **19.0%** reach disbursal |
| Where is the biggest leak? | The **KYC step**: ₹69.7 cr of requested loans lost there (46.5% of all value lost) |
| Who struggles at KYC? | **Web / Tier-2: 25% pass** vs iOS / Metro: 58%. Fix: video-KYC slots, upload UX |
| Anything broken? | **iOS e-sign success fell to 24% in Jul 2026** (typical 85%): a bad app release, invisible in the overall average |
| Is the app sticky? | Month-1 retention **59% → 72%** for cohorts after the onboarding redesign (before/after, so confirm with a test) |
| Who isn't on the app? | 60+ customers: 26–32% registered vs 80%+ for under-30s. A ranked list of branch-dependent customers to migrate |
| Does the personalised banner work? | Disbursal **2.22% → 3.14% (+41%, p < 0.0001**, 95% CI +0.60 to +1.23 pp). Complaints unchanged (p = 0.60). **Ship**, prioritising engaged users |
| What's it worth? | ≈ 366 extra loans per 40,000 users, ≈ ₹12 cr disbursed, ≈ ₹0.5 cr first-year net revenue |

The A/B analysis is done the way a bank's analytics team would review it (`c360/experiment.py`):
- **Sample size planned up front**: 15,126 users per group to detect +0.5 pp at 80% power; the test had 19,997.
- **Sample-ratio-mismatch check** (chi-square) to confirm randomisation worked.
- **Two-proportion z-test** with a 95% confidence interval; a test checks it equals the chi-square result.
- A **guardrail metric** (complaints) must not get worse.
- **Segment breakdown** with a Bonferroni correction: the lift comes from high and medium-engagement users; low-engagement users show none.

## Next-best-action results (held-out 30% of customers)

| Model | ROC-AUC | Lift in top 10% | Base rate |
|---|---|---|---|
| Fixed deposit propensity | 0.716 | 3.5× | 9.3% |
| Credit card propensity | 0.718 | 3.0× | 7.3% |
| Personal loan propensity | 0.814 | 4.4× | 3.8% |
| Churn (next 90 days) | 0.815 | 5.6× | 5.2% |

- Calling the model's top 10% finds **3 to 5.6× more buyers** than an untargeted list. The dashboard's campaign simulator shows the ₹ uplift and ROI on real held-out outcomes.
- 1,531 customers get **"no call (low value)"**, and 288 DND customers are never contacted. Avoiding spam is part of the design.

## SQL (PostgreSQL) highlights
`sql/02_features.sql` builds behavioural features in the warehouse:
- **RFM quintiles** with `NTILE(5)`
- **6-month balance trend** with `REGR_SLOPE`
- **Income stability** as `STDDEV_SAMP / AVG` of monthly credits
- **Months of net outflow**, using `FILTER` and `DENSE_RANK` over months

`sql/03_analysis.sql` answers business questions:
- Cross-sell penetration (`ROLLUP`)
- **Product-pair affinity / lift** (`CROSS JOIN LATERAL` + self-join)
- Branch league table (`RANK`)
- RFM segments vs actual churn
- The **salary-account gap**: salaried customers whose salary goes to another bank

`sql/05_digital_analysis.sql` (digital channels):
- **Loan funnel** with `LAG` and `FIRST_VALUE` window functions; **₹ lost per step** with `SUM() OVER ()`
- KYC pass rate by device × city tier with `FILTER` and `BOOL_OR`
- Monthly e-sign success by device, which exposes the broken iOS release
- Time to disburse with `PERCENTILE_CONT` (median and p90)
- **MAU** and month-on-month growth; **cohort retention** matrix (blank where a cohort is too young)
- Digital adoption by age and city with `ROLLUP`; top customers to migrate from branch to app with `NTILE`

## How the next best action is chosen
```
expected value(product) = P(buy in 90 days) × annual revenue (FD ₹3,000 · card ₹4,500 · PL ₹12,000)
expected value(retention) = P(churn) × customer value × 30% save rate
→ drop ineligible offers (already held · PL needs income ≥ ₹25k, age 21-60, no open complaint)
→ if P(churn) > 35%: retention call only, never a sales pitch
→ if best value < ₹150 or customer is on DND: no call
```
Probabilities are re-scaled to true base rates (class-weighted models inflate them), so expected values are in real rupees.

## Dashboard (`streamlit run app.py`)
- **RM call list:** filter by branch or RM, then download as CSV.
- **Customer 360 profile:** holdings, 12-month balance chart, model scores and offer reasons.
- **Segments:** K-means segments with business names (Affluent savers, Slipping away, Digital natives…) and an RFM heat-map.
- **Campaign simulator:** model-ranked vs random targeting using actual outcomes.
- **Model quality** and **live SQL analytics** (customer and digital queries, with the SQL shown).
- **Digital loan funnel:** funnel chart, KYC pass rate by device and city, e-sign trend, ₹ leak table, channel conversion.
- **App adoption:** registered vs active users, cohort-retention heat-map, adoption gaps, migration list.
- **A/B test:** result, confidence interval, guardrail, segment lift, ₹ impact, and a **sample-size calculator** for the next test.

**Power BI:** `python -m c360.digital` also writes a star schema to `data/powerbi/`: `dim_customer` plus
`fact_journey`, `fact_app_activity` and `fact_experiment`. Load these into Power BI and relate them on `customer_id`.

## Run it
```powershell
pip install -r requirements.txt
$env:DATABASE_URL = "postgresql://postgres:<your-password>@localhost:5432/bankml"
python -m c360.generate      # 6,000 customers + 72,000 monthly rows
python -m c360.pipeline      # Postgres load + SQL features + models + next best action
python -m c360.digital       # digital journeys, app usage, A/B test → SQL analysis + report + Power BI files
pytest                       # 15 tests (SQL features, funnel vs pandas, A/B maths, eligibility rules, model lift)
streamlit run app.py
```

## Honest limitations
- **Synthetic customers**, with outcomes driven by plausible behavioural signals. Product values are illustrative assumptions.
- The digital data is simulated with known patterns planted in it (KYC friction, the iOS bug, the redesign). The point is showing the analysis finds them; tests check that it does.
- The retention jump is a before/after comparison, so seasonality or marketing could also explain it. Only the A/B test is causal.
- Propensity ≠ causal uplift: the next step is an **uplift model** trained on a randomised control group, to target customers the *call* changes, not those who would buy anyway.
