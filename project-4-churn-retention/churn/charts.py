"""Report figures (matplotlib, saved to reports/figures)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from churn.config import FIGURES, IDR_PER_INR, PRETTY

BLUE, ORANGE, GREY = "#2E5A88", "#E07B39", "#9AA5B1"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


def lapse_by_trend(df: pd.DataFrame):
    b = pd.cut(df["trx_change_pct"], [-1.01, -0.5, -0.2, 0, 0.2, np.inf],
               labels=["< -50%", "-50% to -20%", "-20% to 0%", "0% to +20%", "> +20%"])
    rate = df.groupby(b, observed=True)["attrited"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar_label(ax.bar(rate.index.astype(str), rate.values * 100, color=BLUE), fmt="%.0f%%")
    ax.set(title="Card lapse rate by change in transactions (2023 vs 2022)",
           ylabel="Lapse rate (%)", xlabel="Change in annual transaction count")
    _save(fig, "01_lapse_by_trx_trend.png")
    return rate


def roc(y, scores: dict):
    fig, ax = plt.subplots(figsize=(5, 5))
    for (label, p), c in zip(scores.items(), [GREY, BLUE]):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{label} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#ccc")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Hold-out ROC")
    ax.legend(loc="lower right")
    _save(fig, "02_roc.png")


def gains(g: pd.DataFrame):
    x = np.arange(0, 11) * 10
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, np.r_[0, g["cum_capture"] * 100], marker="o", color=BLUE, lw=2,
            label="Lapsers captured")
    ax.plot(x, np.r_[0, g["cum_value_capture"] * 100], marker="s", color=ORANGE, lw=2,
            label="Value-at-risk captured")
    ax.plot(x, x, ls="--", color="#ccc", label="Random")
    ax.set(xlabel="% of renewal-due customers contacted (ranked by risk)", ylabel="% captured",
           title="Ranking by risk finds lapsers, not value")
    ax.legend()
    _save(fig, "03_gains.png")


def shap_importance(imp: pd.Series):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([PRETTY.get(i, i) for i in imp.index], imp.values, color=BLUE)
    ax.set(title="What drives card lapse? (mean |SHAP|, XGBoost)",
           xlabel="Mean |contribution| to log-odds")
    _save(fig, "04_shap_importance.png")


def shap_dependence(x: pd.Series, contrib: pd.Series):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x.clip(-1, 2), contrib, s=6, alpha=0.4, color=BLUE)
    ax.axhline(0, color="#999", lw=1)
    ax.set(xlabel="Transaction change 2023 vs 2022 (capped at +200%)",
           ylabel="SHAP contribution (log-odds of lapse)",
           title="Falling usage sharply increases lapse risk")
    _save(fig, "05_shap_trx_change.png")


def targeting_depth(roi: pd.DataFrame):
    inr_lakh = roi["cum_net_value_idr"] / IDR_PER_INR / 1e5
    best = inr_lakh.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(roi["value_decile"] * 10, inr_lakh, marker="o", color=BLUE, lw=2)
    ax.scatter([roi.loc[best, "value_decile"] * 10], [inr_lakh[best]], s=120, color=ORANGE,
               zorder=5, label=f"Optimum: top {int(roi.loc[best, 'value_decile'] * 10)}%")
    ax.axhline(0, color="#999", lw=1)
    ax.set(xlabel="% of renewal-due customers targeted (ranked by expected value)",
           ylabel="Cumulative net value (₹ lakh)",
           title="Retention campaign: how deep should we go?")
    ax.legend()
    _save(fig, "06_targeting_depth.png")


def sensitivity_heatmap(sens: pd.DataFrame):
    pv = sens.pivot(index="save_rate_multiplier", columns="incentive_multiplier",
                    values="net_value_idr") / IDR_PER_INR / 1e5
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(pv.values, cmap="Blues", origin="lower")
    ax.set_xticks(range(len(pv.columns)), [f"{c:.2f}x" for c in pv.columns])
    ax.set_yticks(range(len(pv.index)), [f"{r:.2f}x" for r in pv.index])
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > pv.values.max() * 0.6 else "black")
    ax.set(xlabel="Offer incentive cost vs base case", ylabel="Offer save rate vs base case",
           title="Net campaign value (₹ lakh) under 25 stress scenarios")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, "07_sensitivity.png")
