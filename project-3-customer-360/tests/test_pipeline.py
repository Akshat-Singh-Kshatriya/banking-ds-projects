import pandas as pd
import pytest

from c360 import pipeline
from c360.generate import generate


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c360")
    pipeline.DATA, pipeline.MODELS = tmp / "data", tmp / "models"
    pipeline.DATA.mkdir()
    c, h = generate(n=4000, seed=7)
    c.to_csv(pipeline.DATA / "customers.csv", index=False)
    h.to_csv(pipeline.DATA / "monthly_history.csv", index=False)
    return pipeline.run(pipeline.DATA / "customers.csv", schema="c360_test")


def test_generator_is_deterministic():
    a, _ = generate(n=300, seed=1)
    b, _ = generate(n=300, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_cannot_buy_product_already_held():
    c, _ = generate(n=2000, seed=3)
    assert not (c["has_fd"] & c["y_fd"]).any()
    assert not (c["has_credit_card"] & c["y_credit_card"]).any()


def test_models_beat_random(result):
    for name, m in result["metrics"].items():
        assert m["roc_auc"] > 0.65, (name, m)
        assert m["lift_top10pct"] > 1.5, (name, m)


def test_nba_respects_rules(result):
    s = result["scored"]
    assert (s.loc[s["do_not_contact"].astype(bool), "action"] == "none (DND)").all()
    assert not ((s["action"] == "fd") & (s["has_fd"] == 1)).any()
    assert not ((s["action"] == "credit_card") & (s["has_credit_card"] == 1)).any()
    pl = s[s["action"] == "personal_loan"]
    assert (pl["monthly_income"] >= 25_000).all() and pl["age"].between(21, 60).all()
    assert (pl["complaints_90d"] == 0).all()
    # high churn-risk customers get a retention call, never a sales pitch
    risky = s[(s["p_churn"] > 0.35) & ~s["action"].str.startswith("none")]
    assert (risky["action"] == "retention").all()


def test_every_recommendation_has_reasons(result):
    s = result["scored"]
    acted = s[~s["action"].str.startswith("none")]
    assert len(acted) > 0
    assert acted["reasons"].str.len().gt(0).all()


def test_segments_are_named(result):
    assert result["scored"]["segment"].nunique() == 5
    assert "Slipping away" in set(result["scored"]["segment"])


def test_sql_rfm_and_behaviour_features(result):
    s = result["scored"]
    for c in ["R", "F", "M"]:
        assert set(s[c]) == {1, 2, 3, 4, 5}
        assert s[c].value_counts().max() - s[c].value_counts().min() <= 1  # NTILE gives equal-sized quintiles
    # recency score 5 = most recent activity
    assert s.groupby("R")["last_txn_days"].mean().is_monotonic_decreasing
    # customers whose balance is draining (generator trend < 0.8) get a negative SQL slope on average
    assert s.loc[s["balance_trend_3m"] < 0.8, "balance_slope_6m"].mean() < 0 < s.loc[s["balance_trend_3m"] > 1.0, "balance_slope_6m"].mean()


def test_analysis_queries_run(result):
    from c360.db import named_queries, run_query
    for name in named_queries("c360_test"):
        assert len(run_query(name, "c360_test")) > 0, name
