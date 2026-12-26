"""Aspect-level sentiment: how do owners feel about straps, service, price...

Each post is split into sentences; a sentence counts toward an aspect when it
matches that aspect's keywords, and is scored with VADER (a lexicon model made
for informal text). Uncertainty comes from resampling threads, because
sentences inside one thread are not independent.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .clean import sentences
from .lexicon import ASPECTS

_ASPECT_RE = {name: re.compile(pattern) for name, pattern in ASPECTS.items()}


def aspects_in(sentence: str) -> list[str]:
    low = sentence.lower()
    return [name for name, rx in _ASPECT_RE.items() if rx.search(low)]


def aspect_sentences(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (sentence, aspect) with its VADER compound score."""
    sia = SentimentIntensityAnalyzer()
    rows = []
    for post_id, brand, thread, text in zip(df.index, df["brand"], df["thread"], df["text"]):
        for sent in sentences(text):
            hits = aspects_in(sent)
            if not hits:
                continue
            score = sia.polarity_scores(sent)["compound"]
            rows.extend((post_id, brand, thread, a, score, sent) for a in hits)
    return pd.DataFrame(rows, columns=["post", "brand", "thread", "aspect", "score", "sentence"])


def _cluster_ci(g: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    per_thread = g.groupby("thread")["score"].agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(per_thread), size=(n_boot, len(per_thread)))
    means = per_thread[idx, 0].sum(axis=1) / per_thread[idx, 1].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def aspect_summary(sent: pd.DataFrame, n_posts: dict[str, int], n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (aspect, brand), g in sent.groupby(["aspect", "brand"]):
        lo, hi = _cluster_ci(g, n_boot, rng)
        rows.append({
            "aspect": aspect,
            "brand": brand,
            "mention_pct": 100 * g["post"].nunique() / n_posts[brand],
            "sentences": len(g),
            "mean_score": g["score"].mean(),
            "ci_low": lo,
            "ci_high": hi,
            "negative_pct": 100 * (g["score"] <= -0.05).mean(),
            "positive_pct": 100 * (g["score"] >= 0.05).mean(),
        })
    return pd.DataFrame(rows)
