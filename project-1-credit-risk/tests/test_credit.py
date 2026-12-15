"""Unit tests (no database) + integration tests (need Postgres with `python -m credit.db` run)."""
import numpy as np
import pandas as pd
import pytest

from credit import evaluate as ev
from credit.scorecard import FACTOR, OFFSET, Scorecard
from credit.woe import WoEBinner


def _toy(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    cat = rng.choice(["A", "B", "C", "rare"], n, p=[0.5, 0.3, 0.18, 0.02])
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * x + 0.8 * (cat == "C"))))
    df = pd.DataFrame({"x": x, "noise": rng.normal(0, 1, n), "cat": cat,
                       "x_missing": np.where(rng.random(n) < 0.1, np.nan, x)})
    return df, pd.Series((rng.random(n) < p).astype(int))


# ---------- WoE / scorecard (pure python) ----------

def test_woe_bins_are_monotonic_and_informative():
    X, y = _toy()
    b = WoEBinner().fit(X, y, ["x", "noise", "x_missing"], ["cat"])
    rates = b.bins["x"].table["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) >= 0), "bad rate must rise with x"
    iv = b.iv_table().set_index("feature")["iv"]
    assert iv["x"] > 0.3 and iv["noise"] < 0.05
    assert "MISSING" in b.bins["x_missing"].woe
    assert "OTHER" in b.bins["cat"].woe  # 2% category grouped


def test_scorecard_points_and_pd_are_consistent():
    X, y = _toy()
    b = WoEBinner().fit(X, y, ["x"], ["cat"])
    sc = Scorecard(b, ["x", "cat"]).fit(X, y)
    s = sc.score(X)
    assert s.dtype.kind == "i"
    # Scorecard PD ≈ logistic regression PD (points are just a rescaling, up to rounding)
    lr_pd = sc.lr.predict_proba(b.transform(X, sc.features))[:, 1]
    assert np.max(np.abs(sc.predict_pd(X) - lr_pd)) < 0.02
    # Higher score = safer
    assert np.corrcoef(s, X["x"])[0, 1] < -0.5
    # 600 points <=> odds 50:1 good:bad
    assert abs(Scorecard.pd_from_score(600) - 1 / 51) < 1e-9
    assert abs(Scorecard.pd_from_score(620) - 1 / 101) < 1e-9  # +20 points doubles odds


def test_reason_codes_point_to_the_weak_characteristic():
    X, y = _toy()
    b = WoEBinner().fit(X, y, ["x"], ["cat"])
    sc = Scorecard(b, ["x", "cat"]).fit(X, y)
    risky = pd.DataFrame({"x": [3.0], "noise": [0.0], "cat": ["A"], "x_missing": [0.0]})
    reasons = sc.reason_codes(risky)[0]
    assert reasons and reasons[0].startswith("x")


def test_psi_and_ks():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert ev.psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert ev.psi(a, rng.normal(0.8, 1, 5000)) > 0.25
    y = np.r_[np.zeros(500), np.ones(500)]
    assert ev.discrimination(y, np.r_[np.zeros(500), np.ones(500)])["ks"] == 1.0


def test_profit_logic():
    df = pd.DataFrame({"loan_amount": [100_000, 100_000], "interest_rate": [0.16, 0.16], "default_12m": [0, 1]})
    good, bad = ev.loan_profit(df)
    assert good > 0 > bad
    assert bad == pytest.approx(100_000 * (ev.PROCESSING_FEE - ev.EAD_SHARE * ev.LGD))


# ---------- integration with Postgres ----------

def _db_ready():
    try:
        from credit.db import connect
        with connect() as c:
            return c.execute("SELECT to_regclass('credit.applicant_features')").fetchone()[0] is not None
    except Exception:
        return False


needs_db = pytest.mark.skipif(not _db_ready(), reason="Postgres feature table not built (run python -m credit.db)")


@needs_db
def test_feature_table_integrity():
    from credit.db import connect
    with connect() as c:
        n_app, n_feat = c.execute("SELECT (SELECT COUNT(*) FROM credit.applicants), "
                                  "(SELECT COUNT(*) FROM credit.applicant_features)").fetchone()
        assert n_app == n_feat
        bad = c.execute("SELECT COUNT(*) FROM credit.applicant_features WHERE foir <= 0 OR max_dpd_6m > max_dpd_12m "
                        "OR max_dpd_12m > max_dpd_24m OR enquiries_3m > enquiries_6m").fetchone()[0]
        assert bad == 0
        # thin-file applicants have no bureau data at all
        assert c.execute("SELECT COUNT(*) FROM credit.applicant_features WHERE thin_file = 1 "
                         "AND (n_accounts > 0 OR credit_vintage_months IS NOT NULL)").fetchone()[0] == 0


@needs_db
def test_end_to_end_model_quality():
    from credit.train import run
    out = run()
    s = out["summary"]
    oot = s["metrics"]["scorecard"]["oot"]
    assert oot["gini"] > 0.35 and oot["ks"] > 0.25
    assert s["stability"]["score_psi_dev_vs_oot"] < 0.1
    pol = {p["policy"].split(",")[0].split(" (")[0]: p for p in s["policies"]}
    assert pol["Scorecard"]["profit_cr"] > pol["Approve all"]["profit_cr"]
    assert pol["Scorecard"]["profit_cr"] > pol["Knock-out rules"]["profit_cr"]
