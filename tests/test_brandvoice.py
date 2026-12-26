import pandas as pd
import pytest

from brandvoice import distinctive
from brandvoice.clean import sentences, strip_quotes, tokenize
from brandvoice.copyscore import CopyScorer
from brandvoice.sentiment import aspects_in
from brandvoice.topics import fit_topics


def test_strip_quotes_removes_quoted_post_and_signature():
    raw = "bob said:\t\t\tThe old dial was nicer.\t\tClick to expand...I disagree, the new one pops.Sent from my iPhone using Tapatalk"
    assert strip_quotes(raw) == "I disagree, the new one pops."


def test_strip_quotes_handles_short_quote_and_links():
    raw = "amy said:\t\t\tIs it real?\t\t Looks fine to me https://example.com/x View attachment 123"
    assert strip_quotes(raw) == "Looks fine to me"


def test_strip_quotes_leaves_plain_text_alone():
    assert strip_quotes("He said: buy the blue one.") == "He said: buy the blue one."


def test_tokenize_masks_brand_and_model_names():
    text = "Omega's bracelet doesn't fit my Speedmaster 3861"
    assert tokenize(text, mask=True) == ["bracelet", "fit"]
    assert "speedmaster" in tokenize(text, mask=False)


def test_sentences_split_without_whitespace():
    assert sentences("Great strap.Bad clasp though! Ok?") == ["Great strap.", "Bad clasp though!", "Ok?"]


def test_aspects_in():
    assert aspects_in("The clasp on this bracelet is too expensive") == ["Bracelet & strap", "Price & value"]
    assert aspects_in("Nothing relevant here") == []


@pytest.fixture(scope="module")
def toy():
    omega = ["rubber strap dive deep service"] * 80 + ["bracelet clasp dive service comfortable"] * 80
    cartier = ["gold roman numerals elegant dress"] * 80 + ["gold size small elegant wife"] * 80
    return pd.DataFrame({
        "brand": ["omega"] * 160 + ["cartier"] * 160,
        "author": [f"u{i}" for i in range(320)],
        "tokens_masked": omega + cartier,
    })


def test_log_odds_direction(toy):
    terms = distinctive.log_odds(toy, min_posts=5, min_authors=5).set_index("term")
    assert terms.loc["dive", "z"] > 2 and terms.loc["gold", "z"] < -2
    assert terms.loc["dive", "omega_pct"] == 100 and terms.loc["dive", "cartier_pct"] == 0


def test_log_odds_requires_many_authors(toy):
    one_voice = toy.assign(author="same_person")
    assert distinctive.log_odds(one_voice, min_posts=5, min_authors=5).empty


def test_copy_scorer(toy, monkeypatch):
    import brandvoice.topics as topics
    monkeypatch.setattr(topics, "TfidfVectorizer", lambda **kw: __import__("sklearn.feature_extraction.text", fromlist=["x"]).TfidfVectorizer(**{**kw, "min_df": 1, "max_df": 1.0}))
    scorer = CopyScorer(distinctive.log_odds(toy, min_posts=5, min_authors=5), fit_topics(toy, n_topics=2))

    r = scorer.score("Dive deep with a rubber strap")
    assert r.lean > 1.96 and "Omega owners" in r.verdict and r.coverage == 1.0
    assert "Bracelet & strap" in r.aspects

    assert "Cartier owners" in scorer.score("Elegant gold for a small wrist size").verdict
    assert "Too little" in scorer.score("I love pizza and dive").verdict
    assert scorer.score("Just do it").lean is None
    assert scorer.score("Omega Seamaster").product_terms == ["omega", "seamaster"]
