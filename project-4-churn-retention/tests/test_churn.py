"""Unit tests (pure Python) + data tests on the public CSV (run `python -m churn.data` first)."""
import json

import numpy as np
import pandas as pd
import pytest

from churn import economics as ec
from churn.config import FEATS, LEAKY_COLUMNS, MODELS, RAW_CSV, SAVE_RATE
from churn.model import ks_stat, metrics, top_decile

needs_data = pytest.mark.skipif(not RAW_CSV.exists(), reason="run `python -m churn.data` first")


# ---------- metrics -----------------------------------------------------------

def test_metrics_on_perfect_and_random_scores():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    assert ks_stat(y, y.astype(float)) == pytest.approx(1.0)
    assert metrics(y, y.astype(float))["gini"] == pytest.approx(1.0)
    lift, capture = top_decile(y, y.astype(float))
    assert lift == pytest.approx(1 / y.mean()) and capture == pytest.approx(1 / 6)


# ---------- economics ---------------------------------------------------------

def test_clv_is_negative_for_tiny_spenders_and_grows_with_spend():
    v = ec.clv(pd.Series([0.0, 10_000_000, 50_000_000]))
    assert v.iloc[0] < 0 < v.iloc[1] < v.iloc[2]


def test_offer_ev_charges_incentive_to_customers_who_would_stay_anyway():
    # p = 0: nobody would lapse, so an offer saves nothing and only costs money
    saved, cost, ev = ec.offer_ev(p=0.0, clv_idr=1e6, save_rate=0.2, incentive=100_000,
                                  contact_cost=10_000)
    assert saved == 0 and cost == pytest.approx(110_000) and ev < 0


def _toy_scored():
    return pd.DataFrame({
        "p_attrition":        [0.90, 0.90, 0.05, 0.95],
        "clv_idr":            [5e6, -2e5, 5e6, 5e6],
        "engagement_segment": ["Declining", "Declining", "Stable", "Dormant"],
    })


def test_retention_targets_valuable_at_risk_customers_only():
    out = ec.retention_economics(_toy_scored())
    assert out["target"].tolist() == [True, False, False, True]
    assert out.loc[1, "next_best_offer"] == "No offer (let lapse)"   # negative CLV
    # declining customer gets the offer with the best expected value for that segment
    assert out.loc[0, "next_best_offer"] == "Spend-based cashback"


def test_policy_totals_and_sensitivity_direction():
    scored = ec.retention_economics(_toy_scored())
    pol = ec.policy(scored, scored["target"])
    assert pol["net_value_idr"] == pytest.approx(pol["saved_value_idr"] - pol["offer_cost_idr"])
    sens = ec.sensitivity(scored).set_index(["save_rate_multiplier", "incentive_multiplier"])
    assert sens.loc[(1.5, 1.0), "net_value_idr"] > sens.loc[(0.5, 1.0), "net_value_idr"]
    assert sens.loc[(1.0, 0.5), "net_value_idr"] > sens.loc[(1.0, 1.5), "net_value_idr"]


def test_every_offer_has_a_save_rate_for_every_segment():
    for rates in SAVE_RATE.values():
        assert set(rates) == {"Dormant", "Declining", "Stable"}


# ---------- data (public CSV) -------------------------------------------------

@pytest.fixture(scope="module")
def con_and_features():
    from churn.data import build_features, connect
    con = connect()
    return con, build_features(con)


@needs_data
def test_source_label_is_inverted_and_set_by_card_expiry(con_and_features):
    con, _ = con_and_features
    t = con.execute("""SELECT LastExpDate <= 2508 AS expired, Churn, COUNT(*) n
                       FROM raw_customers GROUP BY 1, 2""").df()
    # every expired customer has Churn = 0, every active one Churn = 1
    assert set(map(tuple, t[["expired", "Churn"]].astype(int).to_numpy())) == {(1, 0), (0, 1)}


@needs_data
def test_features_contain_no_leaky_columns(con_and_features):
    _, f = con_and_features
    lowered = {c.lower() for c in f.columns}
    assert not lowered & {c.lower() for c in LEAKY_COLUMNS}
    assert set(FEATS) <= set(f.columns)


@needs_data
def test_population_is_renewal_due_in_window(con_and_features):
    _, f = con_and_features
    due = pd.to_datetime(f["renewal_due_date"])
    assert due.min() >= pd.Timestamp("2024-01-01") and due.max() <= pd.Timestamp("2025-08-01")
    assert (f["tenure_months"] >= 0).all()
    assert len(f) == 4333 and f["attrited"].mean() == pytest.approx(0.664, abs=0.001)


@pytest.mark.skipif(not (MODELS / "metrics.json").exists(), reason="run the pipeline first")
def test_pipeline_results_are_sane():
    m = json.loads((MODELS / "metrics.json").read_text())
    cv = m["models"]["xgboost_5fold_cv"]
    assert 0.80 < cv["auc_mean"] < 0.95, "AUC far from expected: check for leakage or a bug"
    e = m["economics_idr"]
    assert e["policy_ev_optimal"]["net_value_idr"] > e["policy_risk_only_same_size"]["net_value_idr"]
    assert e["sensitivity_net_value_min"] > 0
