import json
import time
import requests
import browser_cookie3
from idds.reddit_client import RedditClient

CORPUS_FILE = "corpus.jsonl"
URL_FILE = "thread_urls.txt"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_session(domain=None):
    s = requests.Session()
    s.headers.update(HEADERS)
    if domain:
        for loader in (browser_cookie3.firefox, browser_cookie3.chrome):
            try:
                s.cookies.update(loader(domain_name=domain))
                break
            except Exception:
                continue
    return s

def write(out, text, score=0, source="", thread=""):
    if text and text not in ("[deleted]", "[removed]") and len(text.strip()) >= 10:
        out.write(json.dumps({
            "text": text.strip(),
            "score": score,
            "source": source,
            "thread": thread,
        }) + "\n")
        return 1
    return 0

def get_json(session, url, params=None, delay=1.0, retries=6):
    d = 3.0
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=15)
            if r.status_code == 429:
                print(f"  rate limited, waiting {d:.0f}s...")
                time.sleep(d)
                d = min(d * 2, 120)
                continue
            r.raise_for_status()
            time.sleep(delay)
            return r.json()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(d)
            d = min(d * 2, 60)

# ---------------------------------------------------------------------------
# Reddit
# ---------------------------------------------------------------------------

def fetch_reddit(out):
    print("\n=== Reddit ===")
    client = RedditClient()
    with open(URL_FILE) as f:
        urls = [l.strip() for l in f if l.strip()]

    saved = 0
    for i, url in enumerate(urls):
        print(f"  [{i+1}/{len(urls)}] {url}")
        try:
            thread = client.fetch_thread(url)
            for c in thread["comments"]:
                saved += write(out, c.get("text", ""), c.get("score", 0), "reddit", thread["title"])
        except Exception as e:
            print(f"    skipped: {e}")
        time.sleep(2.0)
    print(f"  Reddit: {saved} comments")
    return saved

# ---------------------------------------------------------------------------
# Hacker News (Algolia API)
# ---------------------------------------------------------------------------

def fetch_hn(out, pages=20):
    print("\n=== Hacker News ===")
    s = get_session()
    saved = 0
    for page in range(pages):
        try:
            data = get_json(s,
                "https://hn.algolia.com/api/v1/search",
                params={"tags": "comment", "hitsPerPage": 1000, "page": page},
                delay=0.5,
            )
            hits = data.get("hits", [])
            if not hits:
                break
            for h in hits:
                text = h.get("comment_text") or ""
                saved += write(out, text, h.get("points", 0), "hn", h.get("story_title", ""))
            print(f"  page {page+1}: +{len(hits)} (total {saved})")
        except Exception as e:
            print(f"  page {page+1} skipped: {e}")
    print(f"  HN: {saved} comments")
    return saved

# ---------------------------------------------------------------------------
# 4chan (high-escalation examples)
# ---------------------------------------------------------------------------

CHAN_BOARDS = ["pol", "int", "v", "g", "sci"]

def fetch_4chan(out, boards=CHAN_BOARDS, threads_per_board=20):
    print("\n=== 4chan ===")
    s = get_session()
    saved = 0
    for board in boards:
        try:
            catalog = get_json(s, f"https://a.4cdn.org/{board}/threads.json", delay=1.0)
            thread_ids = []
            for page in catalog:
                for t in page.get("threads", []):
                    thread_ids.append(t["no"])
                    if len(thread_ids) >= threads_per_board:
                        break
                if len(thread_ids) >= threads_per_board:
                    break

            for tid in thread_ids:
                try:
                    data = get_json(s, f"https://a.4cdn.org/{board}/thread/{tid}.json", delay=1.0)
                    posts = data.get("posts", [])
                    title = posts[0].get("sub", "") or posts[0].get("com", "")[:60] if posts else ""
                    for p in posts[1:]:
                        text = p.get("com", "")
                        # strip 4chan html tags
                        text = text.replace("<br>", "\n")
                        import re
                        text = re.sub(r"<[^>]+>", "", text)
                        saved += write(out, text, p.get("replies", 0), f"4chan/{board}", title)
                except Exception as e:
                    print(f"    thread {tid} skipped: {e}")
        except Exception as e:
            print(f"  board {board} skipped: {e}")
        print(f"  /{board}/: {saved} total so far")
    print(f"  4chan: {saved} posts")
    return saved

# ---------------------------------------------------------------------------
# Wikipedia Talk pages
# ---------------------------------------------------------------------------

WIKI_CATEGORIES = [
    "Wikipedia:Arbitration/Requests",
    "Wikipedia:Administrators'_noticeboard/Incidents",
]

def fetch_wikipedia_talk(out, num_pages=50):
    print("\n=== Wikipedia Talk pages ===")
    s = get_session()
    saved = 0
    try:
        data = get_json(s, "https://en.wikipedia.org/w/api.php", params={
            "action": "query",
            "list": "recentchanges",
            "rcnamespace": "1",  # Talk namespace
            "rclimit": num_pages,
            "rcprop": "title",
            "format": "json",
        }, delay=0.5)

        titles = [rc["title"] for rc in data["query"]["recentchanges"]]
        for title in titles:
            try:
                page = get_json(s, "https://en.wikipedia.org/w/api.php", params={
                    "action": "query",
                    "titles": title,
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "format": "json",
                }, delay=0.3)
                pages = page["query"]["pages"]
                for pid, pdata in pages.items():
                    content = pdata.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")
                    for line in content.split("\n"):
                        line = line.strip().lstrip(":*#").strip()
                        saved += write(out, line, 0, "wikipedia_talk", title)
            except Exception as e:
                print(f"  {title} skipped: {e}")
    except Exception as e:
        print(f"  Wikipedia skipped: {e}")
    print(f"  Wikipedia: {saved} lines")
    return saved

# ---------------------------------------------------------------------------
# Stack Overflow
# ---------------------------------------------------------------------------

def fetch_stackoverflow(out, pages=10):
    print("\n=== Stack Overflow ===")
    s = get_session()
    saved = 0
    for page in range(1, pages + 1):
        try:
            data = get_json(s, "https://api.stackexchange.com/2.3/comments", params={
                "page": page,
                "pagesize": 100,
                "order": "desc",
                "sort": "votes",
                "site": "stackoverflow",
                "filter": "withbody",
            }, delay=0.5)
            for item in data.get("items", []):
                import re
                text = re.sub(r"<[^>]+>", "", item.get("body", ""))
                saved += write(out, text, item.get("score", 0), "stackoverflow", "")
            print(f"  page {page}: +{len(data.get('items', []))} (total {saved})")
            if not data.get("has_more"):
                break
        except Exception as e:
            print(f"  page {page} skipped: {e}")
    print(f"  Stack Overflow: {saved} comments")
    return saved

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    total = 0
    with open(CORPUS_FILE, "a") as out:
        # total += fetch_reddit(out)
        total += fetch_hn(out)
        total += fetch_4chan(out)
        total += fetch_wikipedia_talk(out)
        total += fetch_stackoverflow(out)

    print(f"\nDone. {total} total entries in {CORPUS_FILE}")

if __name__ == "__main__":
    main()
