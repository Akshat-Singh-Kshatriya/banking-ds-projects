"""Churn models (logistic regression vs XGBoost), validation metrics and SHAP drivers."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import CAT_FEATS, FEATS, NUM_FEATS, SEED


def make_logistic() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATS),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def make_xgboost() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_FEATS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATS),
    ])
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                            eval_metric="logloss", random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def top_decile(y, p) -> tuple[float, float]:
    """(lift, share of all positives captured) in the top 10% by score."""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(p))[: int(np.ceil(len(p) * 0.10))]
    return float(y[top].mean() / y.mean()), float(y[top].sum() / y.sum())


def metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    lift, capture = top_decile(y, p)
    return {"auc": round(auc, 3), "gini": round(2 * auc - 1, 3), "ks": round(ks_stat(y, p), 3),
            "top_decile_lift": round(lift, 2), "top_decile_capture": round(capture, 3)}


def shap_contributions(fitted: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds) from XGBoost, one column per raw feature."""
    Xt = fitted.named_steps["pre"].transform(X)
    names = list(fitted.named_steps["pre"].get_feature_names_out())
    booster = fitted.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(Xt, feature_names=names), pred_contribs=True)[:, :-1]
    df = pd.DataFrame(contrib, columns=names, index=X.index)

    def raw(col: str) -> str:
        col = col.split("__", 1)[1]
        return next((f for f in FEATS if col == f or col.startswith(f + "_")), col)

    return df.T.groupby(raw).sum().T  # one-hot columns summed back to their feature
