"""Check a draft line of copy against how each community actually talks.

This is an *alignment* check, not an effectiveness predictor: the data holds
no outcome (sales, clicks, recall), so nothing here can say an ad will work.
It answers three narrower questions about a draft:

1. Coverage - do owners use these words at all?
2. Lean     - are they words Omega owners use more than Cartier owners?
3. Themes   - which product aspects and conversation themes does it touch?
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .clean import tokenize
from .lexicon import MASK_TERMS
from .sentiment import aspects_in
from .topics import TopicModel

# |z| above this is a difference unlikely to be noise (roughly p < 0.05).
Z_CLEAR = 1.96


@dataclass
class CopyReport:
    text: str
    words: pd.DataFrame            # one row per content word
    coverage: float                # share of content words owners use
    lean: float | None             # mean z of known words; + Omega, - Cartier
    verdict: str
    aspects: list[str] = field(default_factory=list)
    themes: list[tuple[str, float]] = field(default_factory=list)
    product_terms: list[str] = field(default_factory=list)


class CopyScorer:
    def __init__(self, terms: pd.DataFrame, topic_model: TopicModel):
        self.terms = terms.set_index("term")
        self.topic_model = topic_model

    def score(self, text: str) -> CopyReport:
        all_tokens = tokenize(text, mask=False)
        product_terms = [t for t in all_tokens if t in MASK_TERMS]
        tokens = [t for t in all_tokens if t not in MASK_TERMS]

        rows = []
        for tok in dict.fromkeys(tokens):
            if tok in self.terms.index:
                r = self.terms.loc[tok]
                if r.z >= Z_CLEAR:
                    lean = "Omega"
                elif r.z <= -Z_CLEAR:
                    lean = "Cartier"
                else:
                    lean = "shared"
                rows.append({"word": tok, "known": True, "z": float(r.z), "leans": lean,
                             "omega_pct": float(r.omega_pct), "cartier_pct": float(r.cartier_pct)})
            else:
                rows.append({"word": tok, "known": False, "z": np.nan, "leans": "not used by owners",
                             "omega_pct": np.nan, "cartier_pct": np.nan})
        words = pd.DataFrame(rows, columns=["word", "known", "z", "leans", "omega_pct", "cartier_pct"])

        known = words[words["known"]]
        coverage = float(len(known) / len(words)) if len(words) else 0.0
        lean = float(known["z"].mean()) if len(known) else None

        themes: list[tuple[str, float]] = []
        if tokens:
            w = self.topic_model.transform([" ".join(tokens)])[0]
            if w.sum() > 0:
                w = w / w.sum()
                themes = [(self.topic_model.labels[i], float(w[i])) for i in w.argsort()[::-1][:3] if w[i] >= 0.15]

        return CopyReport(
            text=text,
            words=words,
            coverage=coverage,
            lean=lean,
            verdict=_verdict(len(words), len(known), lean),
            aspects=aspects_in(text),
            themes=themes,
            product_terms=product_terms,
        )


def _verdict(n_words: int, n_known: int, lean: float | None) -> str:
    if n_words == 0:
        return "No content words to check (only stopwords or product names)."
    if n_known == 0:
        return "None of these words appear in owner conversations, so there is nothing to compare against."
    if n_known < 2 or n_known / n_words <= 0.5:
        return f"Too little to judge: owners use only {n_known} of {n_words} content words."
    note = "" if n_known >= 3 else " Based on only 2 known words, so treat it as a hint."
    if lean >= Z_CLEAR:
        return "Uses language Omega owners use more than Cartier owners." + note
    if lean <= -Z_CLEAR:
        return "Uses language Cartier owners use more than Omega owners." + note
    return "Shared vocabulary: neither community uses these words clearly more." + note
