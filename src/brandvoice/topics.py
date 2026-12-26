"""Conversation themes via NMF on TF-IDF (brand and model names masked)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TopicModel:
    vectorizer: TfidfVectorizer
    nmf: NMF
    labels: list[str]
    top_terms: list[list[str]]

    def transform(self, tokens: pd.Series | list[str]) -> np.ndarray:
        return self.nmf.transform(self.vectorizer.transform(tokens))


def fit_topics(df: pd.DataFrame, n_topics: int = 10, seed: int = 42) -> TopicModel:
    """Fit on a brand-balanced sample so the larger forum does not set the themes."""
    n = df["brand"].value_counts().min()
    sample = df.groupby("brand").sample(n=n, random_state=seed)
    vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=15, max_df=0.3, sublinear_tf=True)
    X = vec.fit_transform(sample["tokens_masked"])
    nmf = NMF(n_components=n_topics, init="nndsvd", random_state=seed, max_iter=400)
    nmf.fit(X)
    terms = vec.get_feature_names_out()
    top_terms = []
    for comp in nmf.components_:
        picked: list[str] = []
        for i in comp.argsort()[::-1]:
            t = terms[i]
            # skip a bigram/unigram that only repeats words already shown
            if any(set(t.split()) <= set(p.split()) or set(p.split()) <= set(t.split()) for p in picked):
                continue
            picked.append(t)
            if len(picked) == 8:
                break
        top_terms.append(picked)
    labels = [" · ".join(t[:3]) for t in top_terms]
    return TopicModel(vec, nmf, labels, top_terms)


def topic_prevalence(df: pd.DataFrame, model: TopicModel) -> pd.DataFrame:
    """% of each brand's posts whose strongest theme is each topic."""
    W = model.transform(df["tokens_masked"])
    has_topic = W.sum(axis=1) > 0
    dominant = np.where(has_topic, W.argmax(axis=1), -1)
    tab = (
        pd.crosstab(dominant[has_topic], df.loc[has_topic, "brand"].to_numpy(), normalize="columns") * 100
    ).rename_axis(index="topic", columns=None).reset_index()
    tab["label"] = tab["topic"].map(lambda k: model.labels[k])
    tab["top_terms"] = tab["topic"].map(lambda k: ", ".join(model.top_terms[k]))
    tab["diff"] = tab["omega"] - tab["cartier"]
    return tab.sort_values("diff").reset_index(drop=True)
