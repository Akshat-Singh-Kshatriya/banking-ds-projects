"""A/B test analysis done properly: sample-size planning, SRM check, significance, confidence
interval, guardrail metric, segment breakdown and ₹ impact. Uses only scipy.stats."""
import math

import numpy as np
import pandas as pd
from scipy import stats

NET_MARGIN = 0.04   # assumed first-year net revenue per ₹ of personal loan disbursed (after funding & credit cost)


def required_sample_size(p_base: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed PER GROUP to detect an absolute lift of `mde_abs` (two-sided test)."""
    p_alt = p_base + mde_abs
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p_base + p_alt) / 2
    n = ((z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p_base * (1 - p_base) + p_alt * (1 - p_alt)))
         / mde_abs) ** 2
    return math.ceil(n)


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> dict:
    """Sample Ratio Mismatch: if the split isn't ~50/50, assignment is broken and results can't be trusted."""
    total = n_control + n_treatment
    chi2, p = stats.chisquare([n_control, n_treatment], [total * (1 - expected_share), total * expected_share])
    return {"control": n_control, "treatment": n_treatment, "chi2": round(float(chi2), 3),
            "p_value": round(float(p), 4), "ok": bool(p > 0.001)}


def two_proportion_test(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pooled
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)      # unpooled SE for the interval
    z_crit = stats.norm.ppf(1 - alpha / 2)
    diff = p_t - p_c
    return {"control_rate": round(p_c, 5), "treatment_rate": round(p_t, 5), "abs_lift": round(diff, 5),
            "rel_lift": round(diff / p_c, 4) if p_c else None,
            "ci95_low": round(diff - z_crit * se, 5), "ci95_high": round(diff + z_crit * se, 5),
            "z": round(z, 3), "p_value": round(float(p_value), 5), "significant": bool(p_value < alpha)}


def analyse(df: pd.DataFrame) -> dict:
    g = df.groupby("variant")
    n = g.size()
    out = {"srm": srm_check(int(n["control"]), int(n["treatment"]))}
    for metric in ["clicked", "disbursed", "complained"]:
        x = g[metric].sum()
        out[metric] = two_proportion_test(int(x["control"]), int(n["control"]), int(x["treatment"]), int(n["treatment"]))

    base = out["disbursed"]["control_rate"]
    out["planning"] = {"baseline_conversion": base,
                       "users_per_group_for_0.5pp_lift": required_sample_size(base, 0.005),
                       "users_per_group_actual": int(n.min())}

    # Segment view: where does the banner work? (exploratory; Bonferroni-adjusted alpha)
    segs = []
    k = df["engagement"].nunique()
    for seg, d in df.groupby("engagement"):
        gg = d.groupby("variant")
        r = two_proportion_test(int(gg["disbursed"].sum()["control"]), int(gg.size()["control"]),
                                int(gg["disbursed"].sum()["treatment"]), int(gg.size()["treatment"]), alpha=0.05 / k)
        segs.append({"engagement": seg, "users": len(d), **r})
    out["by_engagement"] = pd.DataFrame(segs).sort_values("abs_lift", ascending=False).to_dict("records")

    # ₹ impact: incremental loans if rolled out to everyone (here: the tested base)
    avg_loan = float(df.loc[df["disbursed"], "loan_amount"].mean())
    incr_loans = out["disbursed"]["abs_lift"] * len(df)
    out["impact"] = {"avg_loan": round(avg_loan), "incremental_loans_per_40k_users": round(incr_loans),
                     "incremental_disbursal_cr": round(incr_loans * avg_loan / 1e7, 2),
                     "incremental_net_revenue_cr": round(incr_loans * avg_loan * NET_MARGIN / 1e7, 2),
                     "ci_low_loans": round(out["disbursed"]["ci95_low"] * len(df)),
                     "ci_high_loans": round(out["disbursed"]["ci95_high"] * len(df))}
    d, guard = out["disbursed"], out["complained"]
    harm = guard["significant"] and guard["abs_lift"] > 0
    winners = [s["engagement"] for s in out["by_engagement"] if s["significant"] and s["abs_lift"] > 0]
    if not out["srm"]["ok"]:
        out["decision"] = "INVALID TEST: sample ratio mismatch, fix assignment and rerun"
    elif d["significant"] and d["abs_lift"] > 0 and not harm:
        out["decision"] = (f"SHIP: +{d['rel_lift']:.0%} disbursals, complaints unchanged. "
                           f"Prioritise {' & '.join(winners)} engagement users (no measurable lift for the rest).")
    elif harm:
        out["decision"] = "HOLD: conversion up but the complaint guardrail worsened; investigate first"
    else:
        out["decision"] = "DO NOT SHIP: no significant lift"
    return out
