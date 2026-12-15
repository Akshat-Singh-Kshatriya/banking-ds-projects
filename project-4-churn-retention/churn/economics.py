"""Customer lifetime value, next-best-offer choice and campaign economics."""
import numpy as np
import pandas as pd

from churn.config import ASSUMPTIONS, OFFERS, SAVE_RATE


def annuity_factor(years: int, rate: float) -> float:
    return sum(1 / (1 + rate) ** t for t in range(1, years + 1))


def clv(est_annual_spend: pd.Series, a: dict = ASSUMPTIONS) -> pd.Series:
    """Discounted margin: interchange + revolving interest - cost to serve."""
    revenue = (est_annual_spend * a["interchange_rate"]
               + est_annual_spend / 12 * a["revolve_share"] * a["apr"])
    return (revenue - a["cost_to_serve_idr"]) * annuity_factor(a["clv_years"], a["discount_rate"])


def offer_ev(p, clv_idr, save_rate, incentive, contact_cost):
    """Expected value of making one offer.

    saved = p * s * CLV                              value of lapsers we keep
    cost  = contact + incentive * [(1 - p) + p * s]   incentive goes to everyone who renews,
                                                       including those who'd renew anyway
    """
    saved = p * save_rate * clv_idr
    cost = contact_cost + incentive * ((1 - p) + p * save_rate)
    return saved, cost, saved - cost


def retention_economics(df: pd.DataFrame, save_mult: float = 1.0, incentive_mult: float = 1.0,
                        a: dict = ASSUMPTIONS) -> pd.DataFrame:
    """Best offer per customer; target only where its expected value is positive."""
    p = df["p_attrition"].to_numpy()
    v = df["clv_idr"].to_numpy()
    seg = df["engagement_segment"].to_numpy()
    best = {"ev": np.full(len(df), -np.inf), "offer": np.empty(len(df), dtype=object),
            "saved": np.zeros(len(df)), "cost": np.zeros(len(df))}
    for name, incentive in OFFERS.items():
        s = np.clip(np.array([SAVE_RATE[name][g] for g in seg]) * save_mult, 0, 1)
        saved, cost, ev = offer_ev(p, v, s, incentive * incentive_mult, a["contact_cost_idr"])
        win = ev > best["ev"]
        best["ev"][win], best["offer"][win] = ev[win], name
        best["saved"][win], best["cost"][win] = saved[win], cost[win]
    out = df.copy()
    out["target"] = best["ev"] > 0
    out["next_best_offer"] = np.where(out["target"], best["offer"], "No offer (let lapse)")
    out["best_ev_idr"] = best["ev"]
    out["saved_value_idr"] = best["saved"]
    out["offer_cost_idr"] = best["cost"]
    return out


def policy(scored: pd.DataFrame, mask) -> dict:
    sel = scored[np.asarray(mask)]
    return {"customers_targeted": int(len(sel)),
            "offer_cost_idr": float(sel["offer_cost_idr"].sum()),
            "saved_value_idr": float(sel["saved_value_idr"].sum()),
            "net_value_idr": float(sel["best_ev_idr"].sum())}


def sensitivity(scored: pd.DataFrame, grid=(0.5, 0.75, 1.0, 1.25, 1.5)) -> pd.DataFrame:
    rows = []
    for sm in grid:
        for im in grid:
            s = retention_economics(scored, save_mult=sm, incentive_mult=im)
            rows.append({"save_rate_multiplier": sm, "incentive_multiplier": im,
                         "customers_targeted": int(s["target"].sum()),
                         "net_value_idr": float(s.loc[s["target"], "best_ev_idr"].sum())})
    return pd.DataFrame(rows)
