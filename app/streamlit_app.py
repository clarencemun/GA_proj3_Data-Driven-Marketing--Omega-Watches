"""Explore the analysis and check draft copy: `streamlit run app/streamlit_app.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brandvoice.copyscore import Z_CLEAR, CopyScorer  # noqa: E402

TABLES = ROOT / "reports" / "tables"
ARTIFACTS = ROOT / "artifacts"
COLORS = {"Omega": "#257de0", "Cartier": "#f47230"}
BRAND_SCALE = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))

st.set_page_config(page_title="Omega vs Cartier: owner voice", layout="wide")


@st.cache_resource
def load():
    if not (ARTIFACTS / "copy_scorer.joblib").exists():
        from brandvoice.pipeline import run
        with st.spinner("First run: building the analysis (about a minute)..."):
            run()
    saved = joblib.load(ARTIFACTS / "copy_scorer.joblib")
    tables = {p.stem: pd.read_csv(p) for p in TABLES.glob("*.csv")}
    sentences = pd.read_csv(ARTIFACTS / "aspect_sentences.csv.gz")
    return CopyScorer(saved["terms"], saved["topic_model"]), tables, sentences


def long(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """omega/cartier columns -> one row per brand."""
    out = df.melt(id_vars=[id_col], value_vars=["omega", "cartier"], var_name="brand", value_name="pct")
    out["brand"] = out["brand"].str.title()
    return out


def dumbbell(df: pd.DataFrame, id_col: str, order: list[str], x_title: str):
    base = alt.Chart(long(df, id_col)).encode(
        y=alt.Y(f"{id_col}:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
    )
    rule = base.mark_rule(color="#c2c2c2", strokeWidth=2).encode(x="min(pct):Q", x2="max(pct):Q")
    dots = base.mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2).encode(
        x=alt.X("pct:Q", title=x_title),
        color=alt.Color("brand:N", scale=BRAND_SCALE, title=None, legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip(f"{id_col}:N", title="item"), alt.Tooltip("brand:N"),
                 alt.Tooltip("pct:Q", format=".1f", title="% of posts")],
    )
    return (rule + dots).properties(height=alt.Step(28))


scorer, T, sentences = load()

st.title("What Omega and Cartier owners talk about")
st.caption(
    "Forum posts from WatchUSeek's Omega and Cartier boards, 2021 onwards. "
    "Brand and model names are removed before comparing language."
)

tab_copy, tab_words, tab_themes, tab_aspects, tab_method = st.tabs(
    ["Copy check", "Distinctive words", "Themes", "Aspects & sentiment", "Method & limits"]
)

with tab_copy:
    st.subheader("Check a draft line against owner language")
    st.info(
        "This checks **alignment with how owners talk**, not whether an ad will work. "
        "The data has no sales, click or recall outcomes, so effectiveness cannot be predicted from it."
    )
    text = st.text_input("Draft tagline or sentence", "Built for the deep, serviced for a lifetime")
    if text.strip():
        r = scorer.score(text)
        c1, c2, c3 = st.columns(3)
        c1.metric("Words owners use", f"{int(r.words['known'].sum())} of {len(r.words)}")
        c2.metric("Lean (z)", "n/a" if r.lean is None else f"{r.lean:+.1f}",
                  help=f"Average over known words. Above +{Z_CLEAR} leans Omega, below -{Z_CLEAR} leans Cartier.")
        c3.metric("Aspects touched", len(r.aspects))
        st.markdown(f"**{r.verdict}**")
        if r.product_terms:
            st.caption("Ignored as brand or model names: " + ", ".join(dict.fromkeys(r.product_terms)))
        if len(r.words):
            show = r.words.rename(columns={
                "word": "Word", "leans": "Leans", "z": "z-score",
                "omega_pct": "% of Omega posts", "cartier_pct": "% of Cartier posts"})
            st.dataframe(
                show.drop(columns="known"), hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.2f")
                               for c in ["z-score", "% of Omega posts", "% of Cartier posts"]},
            )
        left, right = st.columns(2)
        left.markdown("**Product aspects**: " + (", ".join(r.aspects) or "none detected"))
        right.markdown("**Closest conversation themes**: " +
                       ("; ".join(f"{name} ({share:.0%})" for name, share in r.themes) or "none"))

with tab_words:
    st.subheader("Words one community uses more than the other")
    terms = T["distinctive_terms"]
    n = st.slider("Words per side", 5, 30, 15)
    kind = st.radio("Show", ["Single words", "Two-word phrases"], horizontal=True)
    pool = terms[terms["term"].str.contains(" ") == (kind == "Two-word phrases")]
    left, right = st.columns(2)
    for col, part, title in ((left, pool.head(n), "Leans Omega"), (right, pool.tail(n).iloc[::-1], "Leans Cartier")):
        col.markdown(f"**{title}**")
        col.altair_chart(
            dumbbell(part.rename(columns={"omega_pct": "omega", "cartier_pct": "cartier"}), "term",
                     list(part["term"]), "% of the brand's posts using it"),
            width="stretch",
        )
    with st.expander("Full table"):
        st.dataframe(terms, hide_index=True, width="stretch")

with tab_themes:
    st.subheader("Conversation themes")
    prev = T["topic_prevalence"].sort_values("diff", ascending=False)
    st.altair_chart(
        dumbbell(prev, "label", list(prev["label"]), "% of the brand's posts where this is the main theme"),
        width="stretch",
    )
    st.caption("Themes come from NMF topic modelling and are named by their three strongest terms.")
    st.dataframe(
        prev[["label", "omega", "cartier", "top_terms"]].rename(
            columns={"label": "Theme", "omega": "Omega %", "cartier": "Cartier %", "top_terms": "Top terms"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Omega %", "Cartier %"]},
    )
    st.subheader("Which models get discussed")
    models = T["model_share"].assign(brand=lambda d: d["brand"].str.title())
    st.altair_chart(
        alt.Chart(models).mark_bar(size=16, cornerRadiusEnd=4).encode(
            x=alt.X("pct_posts:Q", title="% of the brand's posts mentioning the model"),
            y=alt.Y("model:N", sort="-x", title=None),
            color=alt.Color("brand:N", scale=BRAND_SCALE, title=None, legend=alt.Legend(orient="top")),
            tooltip=["brand", "model", alt.Tooltip("pct_posts:Q", format=".1f", title="% of posts")],
        ).properties(height=420),
        width="stretch",
    )

with tab_aspects:
    st.subheader("Product aspects: how often, and how people feel")
    asp = T["aspect_sentiment"].assign(brand=lambda d: d["brand"].str.title())
    order = asp[asp["brand"] == "Omega"].sort_values("mention_pct", ascending=False)["aspect"].tolist()
    left, right = st.columns(2)
    wide = asp.pivot(index="aspect", columns="brand", values="mention_pct").reset_index()
    wide.columns = ["aspect", "cartier", "omega"]
    left.markdown("**Share of posts mentioning it**")
    left.altair_chart(dumbbell(wide, "aspect", order, "% of the brand's posts"), width="stretch")
    right.markdown("**Mean sentence sentiment (95% interval)**")
    base = alt.Chart(asp).encode(
        y=alt.Y("aspect:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
        yOffset=alt.YOffset("brand:N", sort=["Omega", "Cartier"]),
        color=alt.Color("brand:N", scale=BRAND_SCALE, title=None, legend=alt.Legend(orient="top")),
    )
    right.altair_chart(
        (base.mark_rule(strokeWidth=2).encode(x=alt.X("ci_low:Q", title="VADER compound, -1 to +1"), x2="ci_high:Q")
         + base.mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2).encode(
             x="mean_score:Q",
             tooltip=["aspect", "brand", alt.Tooltip("mean_score:Q", format=".2f", title="mean sentiment"),
                      alt.Tooltip("negative_pct:Q", format=".0f", title="% negative"),
                      alt.Tooltip("sentences:Q", format=",", title="sentences")])
         ).properties(height=alt.Step(14)),
        width="stretch",
    )
    st.subheader("Read the sentences behind a number")
    c1, c2, c3 = st.columns(3)
    aspect = c1.selectbox("Aspect", order)
    brand = c2.selectbox("Brand", ["Omega", "Cartier"])
    tone = c3.selectbox("Tone", ["Most negative", "Most positive"])
    pick = sentences[(sentences["aspect"] == aspect) & (sentences["brand"] == brand.lower())]
    pick = pick[pick["sentence"].str.len().between(40, 300)].sort_values("score", ascending=tone == "Most negative")
    st.dataframe(pick[["score", "sentence"]].head(15), hide_index=True, width="stretch")

with tab_method:
    st.subheader("How separable are the two communities?")
    ab = T["classifier_ablation"]
    st.dataframe(
        ab.rename(columns={"step": "Evaluation", "balanced_accuracy": "Balanced accuracy",
                           "roc_auc": "ROC AUC", "n_posts": "Posts"})[
            ["Evaluation", "Balanced accuracy", "ROC AUC", "Posts"]],
        hide_index=True, width="stretch",
        column_config={"Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
                       "ROC AUC": st.column_config.NumberColumn(format="%.3f")},
    )
    st.markdown(
        """
- A classifier is used only as a **diagnostic**. Most of its skill came from product names;
  with those hidden and both brands restricted to the same years, it is right about 73% of the time.
- **No outcome data.** Nothing here measures whether copy performs. The copy check reports vocabulary overlap only.
- **One forum, enthusiasts only.** WatchUSeek members are not a sample of all buyers.
- **Sentiment is lexicon-based (VADER).** Words like "fake" score negative regardless of context, which
  pulls the Authenticity aspect down by construction.
- **Threads are approximated** from post order because the original scrape did not save thread ids.
        """
    )
