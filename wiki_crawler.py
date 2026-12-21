#!/usr/bin/env python3
"""
Downloads every article from a MediaWiki wiki (Fandom wikis, Wikipedia-style
sites, etc) through its official API and saves each one as clean text to
data/<silo>/raw/, in the same format crawler.py uses - so build_index.py and
ask.py work on it unchanged.

Use this rather than crawler.py for any MediaWiki site. It asks the wiki's
API (api.php) for a list of all articles and then for each article's body,
so it doesn't need to follow links and doesn't scrape the HTML pages. Many
wikis, Fandom included, refuse scripted requests for their normal pages but
welcome polite ones to the API.

Usage:
    uv run wiki_crawler.py https://subnautica.fandom.com --silo subnautica
    uv run wiki_crawler.py https://subnautica.fandom.com --max-pages 20     # quick test
    uv run wiki_crawler.py https://subnautica.fandom.com/de/api.php -s subnautica-de
    uv run wiki_crawler.py https://subnautica.fandom.com --clean -s subnautica   # start the silo afresh

Pass the wiki's address, or the full api.php address if it isn't at
<site>/api.php (non-English Fandom wikis live at <site>/<lang>/api.php).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup, NavigableString
from tqdm import tqdm

from silos import add_silo_argument, raw_dir

USER_AGENT = "playbook-rag-crawler/1.0 (personal use; contact: internal dxw tool)"
REQUEST_DELAY_SECONDS = 0.5  # be polite - don't hammer the wiki
MAX_RETRIES = 4
FILE_PREFIX = "wiki-"

# Parts of a rendered article that aren't article content.
DROP_SELECTORS = [
    "script", "style", "noscript",
    ".mw-editsection", ".toc", "#toc", ".navbox", "table.navbox", ".printfooter",
    "sup.reference", ".reference", ".mw-references-wrap", "ol.references",
    ".gallery", ".wikia-gallery", ".noprint", ".mw-empty-elt", "figure img",
]
BLOCK_TAGS = ["p", "li", "tr", "dt", "dd", "div", "blockquote", "pre", "caption", "figcaption", "table", "ul", "ol"]


class WikiError(Exception):
    pass


def api_url_from(url: str) -> str:
    """Accept either the wiki's address or its api.php address."""
    parsed = urlparse(url if "://" in url else f"https://{url}")
    if not parsed.netloc:
        raise ValueError(f"not a URL: {url!r}")
    if parsed.path.endswith("api.php"):
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return f"{parsed.scheme}://{parsed.netloc}/api.php"


def api_get(session: requests.Session, api_url: str, params: dict) -> dict:
    """One API call, with retries for rate limiting and a busy wiki."""
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = session.get(api_url, params=params, timeout=30)
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                raise WikiError(f"could not reach {api_url}: {e}") from e
            time.sleep(2 ** attempt)
            continue

        if resp.status_code in (429, 503):
            wait = int(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
            time.sleep(min(wait, 60))
            continue
        if resp.status_code == 403:
            raise WikiError(
                f"403 Forbidden from {api_url}. The wiki is refusing this crawler; "
                "check the address is right and try again later rather than working around it."
            )
        if resp.status_code == 404:
            raise WikiError(f"404 Not Found: {api_url} - is this a MediaWiki site? Try passing the full api.php address.")
        resp.raise_for_status()

        try:
            data = resp.json()
        except ValueError as e:
            raise WikiError(f"{api_url} did not return JSON - is this a MediaWiki api.php address?") from e

        error = data.get("error")
        if error:
            if error.get("code") == "maxlag":
                time.sleep(int(resp.headers.get("Retry-After", 5)))
                continue
            raise WikiError(f"API error {error.get('code')}: {error.get('info')}")
        return data
    raise WikiError(f"gave up on {api_url} after {MAX_RETRIES} retries (the wiki is busy or rate-limiting)")


def site_info(session: requests.Session, api_url: str) -> dict:
    general = api_get(session, api_url, {"action": "query", "meta": "siteinfo", "siprop": "general"})["query"]["general"]
    return {"name": general.get("sitename", ""), "server": general["server"], "articlepath": general["articlepath"]}


def page_url(info: dict, title: str) -> str:
    server = info["server"]
    if server.startswith("//"):
        server = "https:" + server
    return server + info["articlepath"].replace("$1", quote(title.replace(" ", "_"), safe="/:()'!,"))


def list_pages(session: requests.Session, api_url: str, namespace: int):
    """Yield (pageid, title) for every non-redirect article in `namespace`."""
    params = {"action": "query", "list": "allpages", "apnamespace": str(namespace),
              "apfilterredir": "nonredirects", "aplimit": "max"}
    while True:
        data = api_get(session, api_url, params)
        for page in data.get("query", {}).get("allpages", []):
            yield page["pageid"], page["title"]
        cont = data.get("continue")
        if not cont:
            return
        params = {**params, **cont}
        time.sleep(REQUEST_DELAY_SECONDS)


def html_to_text(html: str) -> str:
    """Turn an article's rendered HTML into plain text, with '## heading'
    lines so build_index.py can chunk it by section."""
    soup = BeautifulSoup(html, "lxml")
    for selector in DROP_SELECTORS:
        for tag in soup.select(selector):
            tag.decompose()

    # Portable infoboxes (Fandom): keep them as "Label: value" lines.
    for item in soup.select(".pi-data"):
        label = item.select_one(".pi-data-label")
        value = item.select_one(".pi-data-value")
        if label and value:
            item.replace_with(NavigableString(
                f"\n{label.get_text(' ', strip=True)}: {value.get_text(', ', strip=True)}\n"))
    for title in soup.select(".pi-title"):
        title.replace_with(NavigableString(f"\n{title.get_text(' ', strip=True)}\n"))

    for level in range(2, 7):
        for h in soup.find_all(f"h{level}"):
            heading = h.get_text(" ", strip=True)
            h.replace_with(NavigableString(f"\n\n{'#' * level} {heading}\n\n" if heading else "\n"))

    for cell in soup.find_all(["td", "th"]):
        cell.append(NavigableString(" | "))
    for br in soup.find_all("br"):
        br.replace_with(NavigableString("\n"))
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before(NavigableString("\n"))
        tag.append(NavigableString("\n"))
    for p in soup.find_all("p"):
        p.append(NavigableString("\n"))

    lines = []
    for line in soup.get_text().split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip().rstrip("|").strip()
        lines.append(line)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch_article(session: requests.Session, api_url: str, pageid: int) -> str:
    data = api_get(session, api_url, {"action": "parse", "pageid": str(pageid), "prop": "text",
                                      "disableeditsection": "1", "disabletoc": "1"})
    return data.get("parse", {}).get("text", "")


def file_name(title: str, pageid: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:80] or "page"
    return f"{FILE_PREFIX}{slug}-{pageid}.json"


def crawl_wiki(wiki_url: str, silo: str, max_pages: int | None = None,
               namespace: int = 0, clean: bool = False) -> list[dict]:
    api_url = api_url_from(wiki_url)
    out_dir = raw_dir(silo)
    os.makedirs(out_dir, exist_ok=True)
    if clean:
        for old in glob.glob(os.path.join(out_dir, f"{FILE_PREFIX}*.json")):
            os.remove(old)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    info = site_info(session, api_url)
    print(f"Wiki: {info['name'] or api_url} ({api_url})")

    pages = []
    seen = 0
    with tqdm(desc="downloading", unit="page") as pbar:
        for pageid, title in list_pages(session, api_url, namespace):
            if max_pages is not None and seen >= max_pages:
                break
            seen += 1
            time.sleep(REQUEST_DELAY_SECONDS)
            try:
                html = fetch_article(session, api_url, pageid)
            except WikiError as e:
                if "403" in str(e):
                    raise
                print(f"  ! skipped {title!r}: {e}")
                pbar.update(1)
                continue

            text = html_to_text(html)
            if len(text) >= 40:  # skip stubs and empty pages, like crawler.py
                page = {"url": page_url(info, title), "title": title, "text": text}
                with open(os.path.join(out_dir, file_name(title, pageid)), "w", encoding="utf-8") as f:
                    json.dump(page, f, ensure_ascii=False, indent=2)
                pages.append(page)
            pbar.update(1)
            pbar.set_postfix(saved=len(pages))
    return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wiki_url", help="The wiki's address (e.g. https://subnautica.fandom.com) or its api.php address")
    parser.add_argument("--max-pages", type=int, default=None, help="Stop after this many articles (useful for a quick test)")
    parser.add_argument("--namespace", type=int, default=0, help="MediaWiki namespace to download (default 0: articles)")
    parser.add_argument("--clean", action="store_true", help="Delete this silo's previously downloaded wiki pages first")
    add_silo_argument(parser)
    args = parser.parse_args()

    try:
        api_url_from(args.wiki_url)
    except ValueError as e:
        parser.error(str(e))

    try:
        pages = crawl_wiki(args.wiki_url, args.silo, args.max_pages, args.namespace, args.clean)
    except WikiError as e:
        sys.exit(f"Error: {e}")
    print(f"\nDone. Saved {len(pages)} pages to silo '{args.silo}' ({os.path.abspath(raw_dir(args.silo))})")
