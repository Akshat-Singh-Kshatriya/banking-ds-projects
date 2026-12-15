# Personal-loan credit scorecard: PostgreSQL · PySpark · ML · credit economics

A bank-style application scorecard for unsecured personal loans. Raw applications and credit-bureau
history (1.4M monthly DPD records) are loaded into **PostgreSQL**. Features are engineered in **SQL**
and re-implemented in **PySpark** (a parity test checks they match). A **WoE/IV logistic scorecard**
(champion) is benchmarked against a **monotone XGBoost** (challenger). The cut-off is chosen by
**portfolio profit**, not accuracy.

## Results (out-of-time sample: Jul to Dec 2024, never used for training or tuning)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Points scorecard (champion) | 0.730 | 0.459 | 0.333 |
| XGBoost, monotone constraints (challenger) | 0.758 | 0.515 | 0.391 |

| Credit policy (OOT, 7,452 applications) | Approval rate | Bad rate | 12-month profit |
|---|---|---|---|
| Approve everyone | 100% | 6.75% | ₹1.88 cr |
| Knock-out rules (DPD ≥ 60, FOIR > 65%, ≥ 4 enquiries) | 68.1% | 4.22% | ₹4.16 cr |
| **Scorecard, profit-optimal cut-off 565** | **73.7%** | **4.02%** | **₹4.80 cr** |

- The scorecard approves **5.6 points more customers** than the rules, with a **lower bad rate**, and earns **+15% profit**.
- Score PSI development → OOT = **0.019** (stable). Expected loss ₹11.2 cr vs actual ₹11.8 cr (well calibrated).
- Explainability costs **≈ 5.6 Gini points** (scorecard vs XGBoost): a quantified trade-off for the model committee.

![performance](reports/figures/model_performance.png)

## Architecture

```
generate.py ──► data/*.csv ──COPY──► PostgreSQL (schema credit)
                                       │  applicants, bureau_accounts, bureau_monthly (1.4M), bureau_enquiries, loan_outcomes
                                       ├─► sql/02_features.sql ──► applicant_features  (CTEs, FILTER, LAG window)
                                       └─► sql/03_portfolio_analysis.sql (vintage, roll rates, ROLLUP, NTILE)
spark_features.py (PySpark DataFrame API) ── same features ──► parity test vs Postgres
train.py: WoE binning → IV selection → logistic scorecard (points) │ XGBoost challenger
          → validation (test + out-of-time, KS/Gini/PSI/CSI) → profit-based cut-off → reports/model_report.md
app.py (Streamlit): loan decision with what-if & reason codes · cut-off strategy · monitoring · live SQL
```

## Key design decisions (what interviewers probe)
- **Out-of-time validation:** the last 6 months are held out completely. Random splits overstate performance when the population drifts.
- **`interest_rate` excluded:** pricing is set *after* the risk decision, so including it would leak the target.
- **Monotonic WoE bins**, merged until the bad rate moves in one direction. Validators reject scorecards where "more enquiries = safer".
- **Wrong-sign removal:** features whose coefficient would reward risk are dropped iteratively.
- **Cut-off chosen on the dev test set and only reported on OOT**, so the policy numbers are not tuned on the evaluation data.
- **Reason codes:** each decline lists the 3 characteristics where the applicant lost the most points, as an adverse-action notice needs.
- **Economics:** profit = fee + interest margin (rate − 7.5% cost of funds − 1.5% opex on 60% average balance) for performing loans, and −LGD (65%) × EAD (85%) for defaults. Assumptions are in `credit/evaluate.py`.

## Run it
```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt
$env:DATABASE_URL = "postgresql://postgres:<your-password>@localhost:5432/bankml"   # create database bankml first
python -m credit.generate        # synthetic data -> data/
python -m credit.db              # load Postgres + build feature table
python -m credit.train           # models + reports/model_report.md
python -m credit.sql_reports     # reports/sql_insights.md
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-17..."; python -m credit.spark_features
pytest                           # 8 tests incl. Spark-vs-Postgres parity
streamlit run app.py
```

## Honest limitations
- **Data is synthetic.** No public Indian bureau data exists; the generator gives the default a hidden "credit behaviour" driver that the model must infer from the bureau trail. Real-data Gini for personal loans is typically 0.45 to 0.65.
- **No reject inference:** only approved loans have outcomes in reality; this project assumes all applicants were booked.
- **Next steps:** reject inference (parceling), LGD/EAD models, a champion-challenger rollout and a monthly PSI alerting job.
