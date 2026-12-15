# Banking data science portfolio

Four end-to-end projects built for **digital channels and data science / analytics roles in banking** (Python · SQL · ML · DL · PySpark · A/B testing · finance).
Each one answers a real retail-banking question, shows the ₹ impact, and is tested.

| # | Project | Business question | Python | SQL (PostgreSQL) | ML | Deep learning | PySpark | Finance |
|---|---|---|---|---|---|---|---|---|
| 1 | [Credit risk scorecard](project-1-credit-risk/) | Whom should we lend to, and at what cut-off? | ✅ | ✅ features + portfolio analytics | ✅ WoE scorecard, XGBoost | — (explainability wins) | ✅ feature pipeline + parity test | ✅ PD, LGD, EAD, expected loss, profit cut-off |
| 2 | [UPI fraud detection](project-2-fraud-detection/) | Which payments should we stop, in real time? | ✅ real-time scorer | ✅ velocity windows, mule hunting | ✅ XGBoost + rules | ✅ GRU, autoencoder | — | ✅ cost-based thresholds |
| 3 | [Customer 360 & digital banking analytics](project-3-customer-360/) | Where do digital customers drop out, does the new banner work, and whom should RMs call? | ✅ Streamlit, SciPy | ✅ funnel, cohorts, MAU, RFM | ✅ propensity, churn, K-means, **A/B testing** | — | — | ✅ ₹ leak, ₹ impact, ROI |
| 4 | [Credit card churn & retention](project-4-churn-retention/) | Who will let their card lapse at renewal, and who is worth saving with which offer? | ✅ Streamlit | ✅ label audit, features, NTILE gains, ROI by depth (DuckDB) | ✅ LR vs XGBoost, SHAP | — | — | ✅ CLV, expected-value targeting, stress test |

**Headline numbers:**
- **Credit risk:** profit-optimal scorecard approves 74% (vs 68% with knock-out rules) at a lower bad rate (4.0% vs 4.2%), for **+15% portfolio profit**. Out-of-time Gini 0.46, PSI 0.02. Spark and SQL features are identical across all 30,000 applicants.
- **Fraud:** **94% of fraud caught** while challenging only 1.7% of genuine payments, scoring each payment in about 2 ms with SHAP reasons. The deep-learning benchmark shows a GRU at 97% recall and a label-free autoencoder catching 45% of fraud.
- **Customer 360 & digital:** the KYC step loses ₹70 cr of digital loan demand (Web/Tier-2 pass rate 25%); a broken iOS e-sign release was caught; an A/B test shows **+41% disbursals** (p < 0.0001) from a personalised banner. Targeting models give 3.0 to 5.6× lift.
- **Card churn & retention (real public data):** found the published churn label was inverted and leaky, then rebuilt it as renewal risk (AUC 0.885). Targeting the top 39% by expected value earns **₹31.5 lakh net (5.3× ROI), 2.5× more than targeting by risk alone**, and stays positive in all 25 stress scenarios.

Also in this folder: `RESUME_BULLETS.md` · `INTERVIEW_PREP.md` · `extra-sme-banking-app/` (an earlier full-stack
business-banking app with maker-checker payments; not part of the data-science set).

## Setup (Windows)
1. **Python 3.12+**, then in each project: `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt`
2. **PostgreSQL:** create a database: `psql -U postgres -c "create database bankml;"`.
   Then point the code at it: `$env:DATABASE_URL = "postgresql://postgres:<your-password>@localhost:5432/bankml"`
3. **Java 17** (project 1's PySpark job only): `winget install EclipseAdoptium.Temurin.17.JDK`, then set `JAVA_HOME`.
4. Follow the *Run it* section of each project README.

**Data note:** projects 1–3 use synthetic data, generated to mirror Indian retail-banking data (bureau DPD history, UPI
payments, customer holdings), because real bank data is confidential. Project 4 uses a public dataset of
11,314 credit-card customers from an Indonesian bank ([Zenodo, CC-BY 4.0](https://doi.org/10.5281/zenodo.17276615)),
with amounts converted to ₹. Every README states its limitations openly.
