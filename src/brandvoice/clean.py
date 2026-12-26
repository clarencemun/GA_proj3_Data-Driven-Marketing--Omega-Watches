"""Load raw scraped posts and turn them into an analysis-ready table."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .lexicon import BRANDS, MASK_TERMS, STOPWORDS_EXTRA

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "posts.csv.gz"

# Both brands have reasonable volume from 2021 onwards; before that the Omega
# scrape is very thin, so comparing all years would partly compare eras.
WINDOW_START = 2021

# "<user> said:\t\t\t<quoted post>\t\tClick to expand..." is how the forum
# renders a quote once newlines are stripped. The quoted text is someone
# else's post and must not be counted again.
_QUOTE = re.compile(
    r"(?:^|(?<=[.!?\t]))[^\t.!?]{0,40}? said:\t\t\t.*?(?:\t\t(?:Click to expand\.\.\.)?|$)",
    re.S,
)
_SIGNATURE = re.compile(r"Sent from (?:my )?[\w\- ]{0,40}?using \w*[Tt]alk\w*.*$|Sent from my [\w\- ]{1,30}$", re.S)
_NOISE = re.compile(r"https?://\S+|www\.\S+|View attachment \d+|Click to expand\.\.\.")
_TOKEN = re.compile(r"[a-zà-ÿ]+(?:-[a-zà-ÿ]+)*")
_APOSTROPHE = re.compile(r"['’](?:s\b)?")
_SENT = re.compile(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])")

STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | STOPWORDS_EXTRA


def strip_quotes(text: str) -> str:
    """Remove quoted posts, mobile signatures, links and attachment stubs."""
    text = _QUOTE.sub(" ", text)
    text = _SIGNATURE.sub(" ", text)
    text = _NOISE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str, mask: bool = True) -> list[str]:
    """Lower-case word tokens without stopwords or numbers.

    With ``mask=True`` brand and model names are dropped as well, so what is
    left describes how people talk rather than which product they own.
    """
    # "omega's" -> "omega", "don't" -> "dont" (then caught by the stoplist)
    tokens = _TOKEN.findall(_APOSTROPHE.sub("", text.lower()))
    return [
        t for t in tokens
        if len(t) > 1 and t not in STOPWORDS and not (mask and t in MASK_TERMS)
    ]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 2]


def _load_brand(brand: str) -> pd.DataFrame:
    df = pd.DataFrame(json.loads((RAW_DIR / f"{brand}.json").read_text()))
    df["brand"] = brand
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # The scraper walked the forum thread by thread, oldest post first, without
    # saving a thread id. A backwards jump in date therefore marks a new
    # thread. Adjacent threads can merge, which only makes groups coarser.
    block = (df["date"].diff() < pd.Timedelta(0)).cumsum()
    df["thread"] = brand[0] + block.astype(str)
    return df


def build_posts(min_tokens: int = 3) -> pd.DataFrame:
    """Raw JSON -> one clean row per original post."""
    df = pd.concat([_load_brand(b) for b in BRANDS], ignore_index=True)
    n_raw = df.groupby("brand").size()

    df["text"] = df["body"].map(strip_quotes)
    df["tokens"] = df["text"].map(lambda t: " ".join(tokenize(t, mask=False)))
    df["tokens_masked"] = df["text"].map(lambda t: " ".join(tokenize(t, mask=True)))
    df["n_tokens"] = df["tokens"].str.split().str.len()
    df = df[df["n_tokens"] >= min_tokens]
    df = df.drop_duplicates(subset=["brand", "text"])
    df["year"] = df["date"].dt.year
    df = df[["brand", "thread", "author", "date", "year", "text", "tokens", "tokens_masked", "n_tokens"]]
    df = df.reset_index(drop=True)
    df.attrs["n_raw"] = n_raw.to_dict()
    return df


def load_posts(rebuild: bool = False) -> pd.DataFrame:
    """Cached clean posts (built from raw on first use)."""
    if PROCESSED.exists() and not rebuild:
        df = pd.read_csv(PROCESSED, parse_dates=["date"])
        return df.fillna({"tokens_masked": ""})
    df = build_posts()
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED, index=False)
    return df


def in_window(df: pd.DataFrame) -> pd.DataFrame:
    """Posts from the period where both brands are well covered."""
    return df[df["year"] >= WINDOW_START]
