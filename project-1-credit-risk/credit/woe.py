"""Weight-of-Evidence binning and Information Value, written from scratch.

WoE(bin) = ln( %goods in bin / %bads in bin )   (positive = safer than average)
IV       = sum( (%goods - %bads) * WoE )        (<0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, >0.3 strong)

Numeric bins are merged until bad-rate is MONOTONIC in the feature, which is what
risk/model-validation teams expect: "more enquiries never makes you safer".
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "MISSING"


@dataclass
class FeatureBins:
    name: str
    kind: str                      # "numeric" | "categorical"
    edges: list = field(default_factory=list)         # numeric: right-closed upper edges, last = inf
    categories: dict = field(default_factory=dict)    # categorical: value -> bin label
    woe: dict = field(default_factory=dict)           # bin label -> WoE
    table: pd.DataFrame | None = None
    iv: float = 0.0

    def labels(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            lab = pd.cut(x, bins=[-np.inf] + self.edges, right=True).astype(str)
            return lab.where(x.notna(), MISSING)
        return x.map(self.categories).fillna("OTHER").astype(str)

    def transform(self, x: pd.Series) -> pd.Series:
        return self.labels(x).map(self.woe).fillna(0.0).astype(float)


def _stats(lab: pd.Series, y: pd.Series, smooth: float = 0.5) -> pd.DataFrame:
    t = pd.DataFrame({"bin": lab.values, "y": y.values}).groupby("bin", sort=False)["y"].agg(["count", "sum"])
    t.columns = ["count", "bads"]
    t["goods"] = t["count"] - t["bads"]
    G, B = t["goods"].sum(), t["bads"].sum()
    t["bad_rate"] = t["bads"] / t["count"]
    t["dist_good"] = (t["goods"] + smooth) / (G + smooth * len(t))
    t["dist_bad"] = (t["bads"] + smooth) / (B + smooth * len(t))
    t["woe"] = np.log(t["dist_good"] / t["dist_bad"])
    t["iv"] = (t["dist_good"] - t["dist_bad"]) * t["woe"]
    return t


def _numeric_edges(x: pd.Series, y: pd.Series, max_bins: int, min_frac: float) -> list:
    nn = x.notna()
    xv, yv = x[nn].to_numpy(float), y[nn].to_numpy(int)
    qs = np.unique(np.quantile(xv, np.linspace(0, 1, max_bins + 1)))
    edges = list(qs[1:-1]) + [np.inf]
    if len(edges) == 1:
        return edges
    direction = np.sign(pd.Series(xv).corr(pd.Series(yv), method="spearman")) or 1.0
    min_n = max(1, int(min_frac * len(xv)))

    while len(edges) > 1:
        idx = np.searchsorted(edges, xv, side="left")
        cnt = np.bincount(idx, minlength=len(edges))
        bad = np.bincount(idx, weights=yv, minlength=len(edges))
        rate = bad / np.maximum(cnt, 1)
        small = np.flatnonzero(cnt < min_n)
        if len(small):
            i = int(small[0])
        else:
            diffs = np.diff(rate) * direction
            viol = np.flatnonzero(diffs < 0)
            if not len(viol):
                break
            i = int(viol[0])
        # merge bin i with its neighbour: drop the edge between them
        j = i if i < len(edges) - 1 else i - 1
        edges.pop(j)
    return [float(e) for e in edges]


class WoEBinner:
    def __init__(self, max_bins: int = 8, min_frac: float = 0.05):
        self.max_bins, self.min_frac = max_bins, min_frac
        self.bins: dict[str, FeatureBins] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str]) -> "WoEBinner":
        y = y.astype(int).reset_index(drop=True)
        X = X.reset_index(drop=True)
        for c in numeric:
            fb = FeatureBins(c, "numeric", edges=_numeric_edges(X[c], y, self.max_bins, self.min_frac))
            self._finish(fb, X[c], y)
        for c in categorical:
            share = X[c].value_counts(normalize=True)
            cats = {v: (str(v) if share[v] >= self.min_frac else "OTHER") for v in share.index}
            self._finish(FeatureBins(c, "categorical", categories=cats), X[c], y)
        return self

    def _finish(self, fb: FeatureBins, x: pd.Series, y: pd.Series) -> None:
        t = _stats(fb.labels(x), y)
        if fb.kind == "numeric":  # keep bins in numeric order, MISSING last
            order = [b for b in pd.cut(pd.Series(fb.edges), bins=[-np.inf] + fb.edges, right=True).astype(str)
                     if b in t.index] + ([MISSING] if MISSING in t.index else [])
            t = t.loc[order]
        fb.table, fb.woe, fb.iv = t, t["woe"].to_dict(), float(t["iv"].sum())
        self.bins[fb.name] = fb

    def transform(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        feats = features or list(self.bins)
        return pd.DataFrame({c: self.bins[c].transform(X[c]) for c in feats}, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        def strength(v):
            return "useless" if v < 0.02 else "weak" if v < 0.1 else "medium" if v < 0.3 else "strong" if v < 0.5 else "suspicious"
        t = pd.DataFrame({"feature": list(self.bins), "iv": [b.iv for b in self.bins.values()],
                          "bins": [len(b.woe) for b in self.bins.values()]})
        t["strength"] = t["iv"].map(strength)
        return t.sort_values("iv", ascending=False).reset_index(drop=True)
