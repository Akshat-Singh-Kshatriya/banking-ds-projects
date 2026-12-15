"""Digital analytics: SQL funnel/cohort correctness, A/B statistics, Power BI exports."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from c360 import digital, pipeline
from c360.experiment import required_sample_size, srm_check, two_proportion_test
from c360.generate import generate

SCHEMA = "c360_dtest"


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("digital")
    pipeline.DATA, pipeline.MODELS = tmp / "data", tmp / "models"
    pipeline.DATA.mkdir()
    c, h = generate(n=3000, seed=5)
    c.to_csv(pipeline.DATA / "customers.csv", index=False)
    h.to_csv(pipeline.DATA / "monthly_history.csv", index=False)
    pipeline.run(pipeline.DATA / "customers.csv", schema=SCHEMA)   # loads customers into Postgres
    out = digital.run(schema=SCHEMA, data_dir=pipeline.DATA)
    out["tmp"] = tmp
    return out


def test_sql_funnel_matches_pandas(res):
    f = res["queries"]["loan_funnel"]
    ev = res["tables"]["loan_journey_events"]
    expected = ev.groupby("step_no")["journey_id"].nunique()
    assert f.set_index("step_no")["journeys"].astype(int).to_dict() == expected.to_dict()
    assert (np.diff(f["journeys"].astype(int)) <= 0).all()          # a funnel never grows
    assert int(f["journeys"].iloc[0]) == len(res["tables"]["loan_journeys"])


def test_journey_steps_are_complete_and_ordered(res):
    ev = res["tables"]["loan_journey_events"]
    g = ev.groupby("journey_id")
    assert (g["step_no"].max() == g["step_no"].count()).all()          # no skipped steps
    assert g["event_ts"].apply(lambda s: s.is_monotonic_increasing).all()


def test_cohort_retention_leaves_young_cohorts_blank(res):
    coh = res["queries"]["cohort_retention"]
    assert pd.isna(coh["m1_pct"].iloc[-1])                           # newest cohort: no month-1 data yet
    assert coh["m6_pct"].iloc[-6:].isna().all()
    assert pd.to_numeric(coh["m1_pct"].dropna()).between(0, 100).all()


def test_planted_patterns_are_found(res):
    h = res["headline"]
    assert h["biggest_leak_step"] == "kyc_completed"
    assert "Web" in h["kyc_worst"] or "Tier 2" in h["kyc_worst"]
    assert h["m1_retention_after_redesign"] > h["m1_retention_before_redesign"]
    assert res["ab"]["decision"].startswith("SHIP")


def test_two_proportion_z_matches_chi_square():
    x_c, n_c, x_t, n_t = 480, 20_000, 610, 20_000
    r = two_proportion_test(x_c, n_c, x_t, n_t)
    chi2, p, _, _ = chi2_contingency([[x_c, n_c - x_c], [x_t, n_t - x_t]], correction=False)
    assert r["z"] ** 2 == pytest.approx(chi2, rel=1e-3)
    assert r["p_value"] == pytest.approx(p, abs=1e-4)
    assert r["ci95_low"] < r["abs_lift"] < r["ci95_high"]


def test_sample_size_and_srm():
    n = required_sample_size(0.10, 0.02)
    assert 3_500 < n < 4_000                                         # textbook value ≈ 3,841
    assert required_sample_size(0.10, 0.01) > 3 * n                  # half the effect needs ~4x users
    assert srm_check(10_000, 10_050)["ok"]
    assert not srm_check(10_000, 10_600)["ok"]                       # broken randomisation is flagged


def test_powerbi_exports_are_consistent(res):
    paths = digital.export_powerbi(SCHEMA, res["tmp"] / "powerbi")
    fj = pd.read_csv(res["tmp"] / "powerbi" / "fact_journey.csv")
    assert len(paths) == 4
    assert len(fj) == len(res["tables"]["loan_journeys"])
    assert int(fj["disbursed"].sum()) == int(res["queries"]["loan_funnel"]["journeys"].iloc[-1])
