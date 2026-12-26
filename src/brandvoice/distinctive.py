"""Which words does one community use more than the other?

Raw frequency charts mostly show words both groups use ("dial", "strap").
The weighted log-odds ratio with an informative Dirichlet prior (Monroe,
Colaresi & Quinn 2008, "Fightin' Words") instead ranks terms by how reliably
their usage differs, shrinking rare terms toward no difference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from .lexicon import MODEL_FAMILIES


def log_odds(
    df: pd.DataFrame,
    column: str = "tokens_masked",
    ngram_range: tuple[int, int] = (1, 2),
    min_posts: int = 25,
    min_authors: int = 15,
    prior_strength: float = 5000.0,
) -> pd.DataFrame:
    """Term table with a z-score: positive leans Omega, negative leans Cartier.

    Counts are posts containing the term (not occurrences), so one long post
    cannot dominate, and a term must be used by ``min_authors`` different
    people, so one prolific member's habits cannot either.
    """
    vec = CountVectorizer(ngram_range=ngram_range, min_df=min_posts, binary=True, token_pattern=r"\S+")
    X = vec.fit_transform(df[column])
    terms = vec.get_feature_names_out()

    is_omega = (df["brand"] == "omega").to_numpy()
    y_o = np.asarray(X[is_omega].sum(axis=0)).ravel().astype(float)
    y_c = np.asarray(X[~is_omega].sum(axis=0)).ravel().astype(float)
    n_o, n_c = is_omega.sum(), (~is_omega).sum()

    # distinct authors per term
    authors = df["author"].astype("category").cat.codes.to_numpy()
    coo = X.tocoo()
    pairs = pd.DataFrame({"term": coo.col, "author": authors[coo.row]}).drop_duplicates()
    n_authors = np.bincount(pairs["term"], minlength=len(terms))

    pooled = y_o + y_c
    alpha = prior_strength * pooled / pooled.sum()
    a0 = alpha.sum()
    lo_o = np.log((y_o + alpha) / (y_o.sum() + a0 - y_o - alpha))
    lo_c = np.log((y_c + alpha) / (y_c.sum() + a0 - y_c - alpha))
    delta = lo_o - lo_c
    z = delta / np.sqrt(1.0 / (y_o + alpha) + 1.0 / (y_c + alpha))

    out = pd.DataFrame({
        "term": terms,
        "z": z,
        "omega_pct": 100 * y_o / n_o,      # % of Omega posts using the term
        "cartier_pct": 100 * y_c / n_c,
        "posts": pooled.astype(int),
        "authors": n_authors,
    })
    out = out[out["authors"] >= min_authors]
    return out.sort_values("z", ascending=False).reset_index(drop=True)


def model_share(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each brand's posts that mention each model family."""
    rows = []
    for brand, families in MODEL_FAMILIES.items():
        text = df.loc[df["brand"] == brand, "text"].str.lower()
        for name, pattern in families.items():
            rows.append({"brand": brand, "model": name, "pct_posts": 100 * text.str.contains(pattern, regex=True).mean()})
    return pd.DataFrame(rows).sort_values(["brand", "pct_posts"], ascending=[True, False]).reset_index(drop=True)
