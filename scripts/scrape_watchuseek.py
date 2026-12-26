"""Scrape one WatchUSeek sub-forum into data/raw/<brand>.json.

    python scripts/scrape_watchuseek.py omega   --pages 50
    python scripts/scrape_watchuseek.py cartier --pages 59

Replaces the two near-identical notebooks in archive/. Differences:
  * one script for any board, with a polite delay and a retry
  * saves the thread id, so evaluation can keep threads together
  * visits every page of a thread, not just the first
  * authors are stored as salted hashes, never as usernames
  * the broken `like` field is gone (the old loop always wrote to row 0)

NOTE: the selectors are the ones the 2024 notebooks used. The site may have
changed since, and this rewrite has not been run against the live site.
Check the forum's terms of use and robots.txt before running it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = "https://www.watchuseek.com"
BOARDS = {"omega": "/forums/omega.20/", "cartier": "/forums/cartier.481/"}
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (research scraper; low request rate)"}


def get(session: requests.Session, url: str, delay: float) -> BeautifulSoup | None:
    for attempt in range(3):
        time.sleep(delay * (attempt + 1))
        resp = session.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            return BeautifulSoup(resp.text, "lxml")
        if resp.status_code == 404:
            return None
    return None


def thread_urls(session, board: str, pages: int, delay: float) -> list[str]:
    urls: list[str] = []
    for page in range(1, pages + 1):
        soup = get(session, ROOT + board + (f"page-{page}" if page > 1 else ""), delay)
        if soup is None:
            break
        urls += [a["href"] for a in soup.select("div.california-thread-item a.thread-title--gtm")]
    return list(dict.fromkeys(urls))


def thread_posts(session, url: str, delay: float, pseudonym) -> list[dict]:
    thread_id = re.search(r"\.(\d+)/?$", url).group(1)
    posts, page = [], 1
    while True:
        soup = get(session, ROOT + url + (f"page-{page}" if page > 1 else ""), delay)
        if soup is None:
            break
        for cell in soup.select("div.message-cell.message-info-block"):
            content = cell.select_one("div.message-userContent")
            body = cell.select_one("div.bbWrapper")
            if content is None or body is None:
                continue
            name, _, when = content.get("data-lb-caption-desc", "").partition("·")
            posts.append({
                "thread": thread_id,
                "body": body.get_text().replace("\n", ""),
                "author": pseudonym(name.strip()),
                "date": " ".join(when.split()[:3]),
            })
        if soup.select_one("a.pageNav-jump--next") is None:
            break
        page += 1
    return posts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brand", choices=BOARDS)
    ap.add_argument("--pages", type=int, default=5, help="board index pages to walk")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    args = ap.parse_args()

    salt = secrets.token_hex(16)  # thrown away: pseudonyms cannot be reversed

    def pseudonym(name: str) -> str:
        return "u_" + hashlib.sha256((salt + name).encode()).hexdigest()[:10]

    session = requests.Session()
    posts: list[dict] = []
    for url in thread_urls(session, BOARDS[args.brand], args.pages, args.delay):
        posts += thread_posts(session, url, args.delay, pseudonym)
        print(f"\r{len(posts):,} posts", end="")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.brand}.json").write_text(json.dumps(posts, ensure_ascii=False, indent=0))
    print(f"\nwrote {len(posts):,} posts to {OUT_DIR / (args.brand + '.json')}")


if __name__ == "__main__":
    main()
