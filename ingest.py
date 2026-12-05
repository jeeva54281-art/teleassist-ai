"""Refresh the knowledge base from the official pages (run on your own machine).

    python ingest.py            # fetch every URL in data/sources.json -> data/sources_live.json
    TELEASSIST_SOURCES=data/sources_live.json streamlit run app.py

The bundled data/sources.json holds condensed notes taken from each official page on the
'checked' date. This script replaces them with the pages' own text. Review the output before use:
operator pages change often. Pages that load their content with JavaScript are rendered with a
headless browser when Playwright and Google Chrome (or Playwright's Chromium) are installed:
    pip install playwright        # uses your installed Google Chrome; no extra download
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "data" / "sources.json"
OUT = ROOT / "data" / "sources_live.json"
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (TeleAssist AI knowledge-base refresh)"}


def page_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "noscript", "svg", "aside"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    blocks = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "dt", "dd"]):
        t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if len(t) > 25 and t not in blocks:
            blocks.append(t)
    return "\n\n".join(blocks)


_JUNK = re.compile(r"all rights reserved|trademark|cookie|download (the )?app|chat with|call now|sitemap", re.I)


def clean_rendered(text: str) -> str:
    """Turn a rendered page's visible text into FAQ-style entries; drops menus and footers."""
    entries, cur = [], []
    for line in (l.strip() for l in text.splitlines()):
        is_q = line.endswith("?") and len(line.split()) >= 4
        is_step = bool(re.match(r"(step \d+|\d+[.)])\s", line, re.I))
        if not line or _JUNK.search(line) or (len(line.split()) < 5 and not is_q and not is_step):
            continue
        if is_q or line.lower().startswith("step 1"):
            if cur:
                entries.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        entries.append("\n".join(cur))
    return "\n\n".join(e for e in entries if len(e) > 40 and not ("\n" not in e and e.endswith("?")))  # drop collapsed FAQ questions


def render_with_browser(url: str) -> str:
    """Render a JavaScript page with headless Chrome via Playwright. Returns '' if unavailable."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return ""
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
            try:
                page.goto(url, timeout=45000, wait_until="networkidle")
            except Exception:
                pass  # networkidle can time out on busy pages; use what has loaded
            page.wait_for_timeout(2500)
            root = "main" if page.query_selector("main") else "body"
            return clean_rendered(page.inner_text(root))
        finally:
            browser.close()


def refresh(out_path: Path = OUT, verbose: bool = True) -> tuple[list, list]:
    """Fetch every source page. Returns (sources, failed_ids); failed sources keep their notes."""
    RAW.mkdir(parents=True, exist_ok=True)
    sources = json.load(open(SRC, encoding="utf-8"))
    out, failed = [], []
    for s in sources:
        try:
            r = requests.get(s["url"], headers=HEADERS, timeout=30)
            r.raise_for_status()
            (RAW / f"{s['id']}.html").write_text(r.text, encoding="utf-8")
            text = page_text(r.text)
            if len(text) < 300:
                text = render_with_browser(s["url"])
            if len(text) < 300:
                raise ValueError("too little text (page needs JavaScript; pip install playwright)")
            out.append({**s, "text": text, "content_type": "verbatim", "checked": date.today().isoformat()})
            if verbose:
                print(f"ok    {s['id']:14} {len(text):6} chars")
        except Exception as e:
            failed.append(s["id"])
            out.append(s)  # keep the condensed notes for this source
            if verbose:
                print(f"kept  {s['id']:14} notes ({e})")
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return out, failed


def main():
    out, failed = refresh()
    print(f"\nWrote {OUT.relative_to(ROOT)}; {len(failed)} source(s) kept as notes: {', '.join(failed) or 'none'}")
    return 0 if len(failed) < len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
