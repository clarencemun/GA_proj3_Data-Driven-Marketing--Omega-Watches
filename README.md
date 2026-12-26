# What do Omega and Cartier owners actually talk about?

Voice-of-customer analysis of about 25,000 watch-forum posts, built to answer a
marketing question: **which themes should Omega's copy lean into, and which
belong to Cartier?**

![Copy check app](reports/figures/app.png)

> This is a 2026 rebuild of a 2024 General Assembly Data Science Immersive group
> project. The original notebooks, slides and README are kept in
> [`archive/original_2024/`](archive/original_2024/). [What changed and why](#what-changed-from-the-2024-version)
> is at the end.

## Background

Omega held second place in Morgan Stanley's annual Swiss watch ranking for
years, until Cartier overtook it in 2020. This project uses what owners write
on [WatchUSeek](https://www.watchuseek.com)'s Omega and Cartier boards to
describe how the two communities differ, so that copywriting decisions can
start from evidence about customer language rather than opinion.

## Findings

All comparisons use posts from 2021 onwards (19,334 Omega, 5,824 Cartier, from
3,153 and 1,513 authors), with brand and model names removed.

**1. Omega owners talk about wearing and maintaining a tool; Cartier owners talk about choosing an object.**
Omega posts over-index on `service` (6.3% of posts vs 2.9%), `clasp`, `rubber`
straps, `bracelet`, `ceramic` and `titanium`. Cartier posts over-index on
sizing (`large` 9.6% vs 0.9%, `medium`, `size`), precious metal (`gold` 6.5% vs
1.3%), `quartz` and gifting (`wife`).

![Distinctive vocabulary](reports/figures/distinctive_terms.png)

**2. Authenticity is a Cartier conversation, and an anxious one.** 11% of
Cartier posts discuss fakes and authentication against 3% of Omega posts, and
it is the only aspect with negative average sentiment. Trust in provenance is a
theme Omega does not have to fight for.

**3. Service is where both brands are weakest.** It comes up in 16% of posts
for each brand and has the lowest sentiment of the everyday aspects. Omega
owners raise it more in their vocabulary, so after-sales is a credible message
only if the experience backs it up.

![Aspect sentiment](reports/figures/aspect_sentiment.png)

**4. The frame of reference differs.** Omega owners compare against Tudor and
Seiko; Cartier owners against the JLC Reverso. Two models carry each forum:
Seamaster (13% of posts) and Speedmaster (11%) for Omega, Santos (18%) and
Tank (15%) for Cartier.

![Themes](reports/figures/topic_prevalence.png)

**5. The two communities are less different than a classifier first suggests.**
A brand classifier scores 85% balanced accuracy, but most of that is product
names. With those hidden and both brands limited to the same years it is 73%.
The gap between the groups is real but moderate, and it lives mostly in long
posts.

![Classifier ablation](reports/figures/classifier_ablation.png)

### What this means for copy

- Omega's own ground is **engineering you live with**: bracelets, clasps,
  materials, water, daily wear. Owners already use this vocabulary.
- **Elegance, gold and sizing language is Cartier's**. Copy in that register
  borrows a competitor's voice.
- Short brand taglines sit in vocabulary both groups share. The published
  slogans tested here ("exact time for life", "the art of being unique") lean
  neither way, so tagline choice cannot be settled by this data.

## Copy check: what it does and does not do

`streamlit run app/streamlit_app.py` opens an explorer with a copy checker. For
a draft line it reports how many of its words owners use, whether those words
lean Omega or Cartier, and which product aspects and themes it touches.

| Draft | Known words | Lean (z) | Reading |
|---|---|---|---|
| Built for the deep, serviced for a lifetime | 3/4 | +4.3 | Omega language |
| Timeless gold, in a size made for you | 3/3 | -10.9 | Cartier language |
| A bracelet that fits like it was made for your wrist | 3/3 | 0.0 | shared |
| Precision at every depth | 2/2 | +1.1 | shared |
| I love pizza | 1/2 | n/a | too little to judge |

It is an alignment check. The data contains no sales, clicks or recall, so
**nothing here predicts whether an ad will work**, and the tool says so when a
line has too few known words to judge.

## Method

| Step | Module | Approach |
|---|---|---|
| Cleaning | `clean.py` | Strip quoted replies, signatures and links; drop duplicates and posts under 3 content words; infer thread blocks from post order |
| Distinctive words | `distinctive.py` | Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008), counted per post, each term used by 15+ authors |
| Themes | `topics.py` | NMF on TF-IDF, 12 topics, fitted on a brand-balanced sample |
| Aspect sentiment | `sentiment.py` | Keyword-matched sentences scored with VADER; intervals from resampling threads |
| Separability | `classify.py` | TF-IDF + logistic regression, 5-fold CV grouped by thread, shortcuts removed one at a time |
| Copy check | `copyscore.py` | Looks draft words up in the distinctive-word table and topic model |

## Limitations

- **One enthusiast forum.** Members are not a sample of buyers, and Omega's
  board has "what are you wearing this week" threads that inflate words like
  `week` and `weekend`.
- **Uneven coverage.** 2023 supplies most Omega posts; the scrape took recent
  threads first. The 2021+ window reduces this but does not remove it.
- **Lexicon sentiment.** VADER scores words such as "fake" as negative in any
  context, which lowers the Authenticity aspect by construction. Read the
  frequency gap as the firmer finding.
- **Approximate threads.** The 2024 scrape saved no thread id, so threads are
  inferred from date order and neighbouring threads can merge.
- **Hand-built vocabularies.** The model-name mask and aspect keywords in
  `lexicon.py` are curated and incomplete; some sizing words (`large`,
  `medium`) are also Cartier size names.
- **Themes are bag-of-words.** A large general "ownership" topic absorbs about
  a third of posts.

## Run it

```bash
pip install -r requirements.txt
```

```bash
cd src && python -m brandvoice.pipeline
```

```bash
streamlit run app/streamlit_app.py
```

```bash
pytest
```

The pipeline takes about 30 seconds and rewrites `reports/tables/` and
`reports/figures/`. The app builds its inputs on first launch if they are
missing.

## Repository

```
data/raw/            scraped posts (authors pseudonymised)
src/brandvoice/      analysis package
app/                 Streamlit explorer and copy check
scripts/             forum scraper
reports/             generated tables and figures
tests/               unit tests
archive/original_2024/   the bootcamp submission, unchanged
```

`scripts/scrape_watchuseek.py` is a rewrite of the original scraping notebooks
that also saves thread ids. It has not been run against the live site, whose
markup may have changed since 2024.

## What changed from the 2024 version

The original trained a Naive Bayes model to tell Omega posts from Cartier
posts and presented its probability as a measure of how well ad copy would
resonate. Revisiting it showed that claim did not hold:

| Problem in the original | Fix |
|---|---|
| The classifier's score was read as ad effectiveness, with no outcome data | Reframed as a description of customer language; the copy tool reports alignment only |
| The model mostly learned product names and reference numbers | Brand and model names masked before any comparison |
| Random train/test split with quoted replies and duplicates on both sides | Quotes stripped, duplicates dropped, cross-validation grouped by thread |
| Omega posts mostly from 2023, Cartier from 2012-2023 | Comparison restricted to 2021 onwards |
| "Tuning" gain of 0.08 points judged on the test set | Reported with cross-validation and fold spread |
| Raw frequency charts dominated by words both groups use | Weighted log-odds ranks words by reliable difference |
| `like` field always written to the first row by a scraper bug | Field removed; scraper rewritten |
| Usernames committed with every post | Authors replaced by salted hashes |
| README described files and columns that were not in the repo; no requirements file; app missing | Rewritten README, `requirements.txt`, app and tests included |
