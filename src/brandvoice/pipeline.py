"""Run the whole analysis: `python -m brandvoice.pipeline`.

Writes tables to reports/tables, figures to reports/figures and the fitted
objects the app needs to artifacts/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from . import classify, distinctive, figures, sentiment, topics
from .clean import ROOT, WINDOW_START, in_window, load_posts
from .copyscore import CopyScorer

TABLES = ROOT / "reports" / "tables"
ARTIFACTS = ROOT / "artifacts"

# Example lines for the copy-check table. The first two are real brand
# taglines; the rest are made-up drafts and off-topic controls.
EXAMPLE_COPY = [
    "Omega - exact time for life",
    "Cartier - the art of being unique",
    "Built for the deep, serviced for a lifetime",
    "A bracelet that fits like it was made for your wrist",
    "Timeless gold, in a size made for you",
    "Precision at every depth",
    "Just do it",
    "I love pizza",
]


def run(skip_classifier: bool = False) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    posts = load_posts(rebuild=True)
    recent = in_window(posts)
    summary = {
        "window_start": WINDOW_START,
        "posts_clean": posts.groupby("brand").size().to_dict(),
        "posts_in_window": recent.groupby("brand").size().to_dict(),
        "authors_in_window": recent.groupby("brand")["author"].nunique().to_dict(),
        "threads": int(posts["thread"].nunique()),
    }
    by_year = posts.groupby(["year", "brand"]).size().unstack(fill_value=0).reset_index()
    by_year.to_csv(TABLES / "posts_by_year.csv", index=False)

    terms = distinctive.log_odds(recent)
    terms.to_csv(TABLES / "distinctive_terms.csv", index=False)
    models = distinctive.model_share(recent)
    models.to_csv(TABLES / "model_share.csv", index=False)

    topic_model = topics.fit_topics(recent, n_topics=12)
    prevalence = topics.topic_prevalence(recent, topic_model)
    prevalence.to_csv(TABLES / "topic_prevalence.csv", index=False)

    sent = sentiment.aspect_sentences(recent)
    aspects = sentiment.aspect_summary(sent, summary["posts_in_window"])
    aspects.to_csv(TABLES / "aspect_sentiment.csv", index=False)

    scorer = CopyScorer(terms, topic_model)
    examples = []
    for line in EXAMPLE_COPY:
        r = scorer.score(line)
        examples.append({
            "copy": line,
            "known_words": f"{int(r.words['known'].sum())}/{len(r.words)}",
            "lean_z": None if r.lean is None else round(r.lean, 2),
            "verdict": r.verdict,
            "aspects": ", ".join(r.aspects),
        })
    pd.DataFrame(examples).to_csv(TABLES / "copy_examples.csv", index=False)

    if skip_classifier and (TABLES / "classifier_ablation.csv").exists():
        ablation = pd.read_csv(TABLES / "classifier_ablation.csv")
    else:
        ablation = classify.ablation(posts)
        ablation.to_csv(TABLES / "classifier_ablation.csv", index=False)

    joblib.dump({"terms": terms, "topic_model": topic_model}, ARTIFACTS / "copy_scorer.joblib")
    # a few example sentences per aspect and brand, for the app
    sent.assign(abs=sent["score"].abs()).to_csv(ARTIFACTS / "aspect_sentences.csv.gz", index=False)

    figures.make_all(by_year, ablation, terms, models, prevalence, aspects)
    (TABLES / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-classifier", action="store_true", help="reuse the saved ablation table (the slowest step)")
    print(json.dumps(run(ap.parse_args().skip_classifier), indent=2))
