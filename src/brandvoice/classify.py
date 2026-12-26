"""Brand classifier, used as a diagnostic rather than a product.

Question: how separable is the two communities' language once the shortcuts
are taken away? Each step below removes one shortcut the original project's
classifier could exploit, and reports cross-validated balanced accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline

from .clean import in_window


def make_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(token_pattern=r"\S+", min_df=3, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def _cv_scores(df: pd.DataFrame, column: str, grouped: bool, seed: int = 42) -> dict:
    X = df[column].to_numpy()
    y = (df["brand"] == "omega").to_numpy().astype(int)
    if grouped:
        splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, df["thread"])
    else:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    bal, auc = [], []
    for train, test in splits:
        model = make_model().fit(X[train], y[train])
        prob = model.predict_proba(X[test])[:, 1]
        bal.append(balanced_accuracy_score(y[test], prob >= 0.5))
        auc.append(roc_auc_score(y[test], prob))
    return {
        "balanced_accuracy": float(np.mean(bal)),
        "fold_sd": float(np.std(bal)),
        "roc_auc": float(np.mean(auc)),
        "n_posts": int(len(df)),
    }


def ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Balanced accuracy as each evaluation shortcut is removed in turn."""
    recent = in_window(df)
    long_recent = recent[recent["tokens_masked"].str.split().str.len() >= 15]
    steps = [
        ("Random split, all words", df, "tokens", False),
        ("+ keep threads together", df, "tokens", True),
        ("+ hide brand & model names", df, "tokens_masked", True),
        ("+ same years for both brands", recent, "tokens_masked", True),
        ("(same, posts of 15+ words only)", long_recent, "tokens_masked", True),
    ]
    rows = [{"step": name, **_cv_scores(d, col, grouped)} for name, d, col, grouped in steps]
    return pd.DataFrame(rows)
