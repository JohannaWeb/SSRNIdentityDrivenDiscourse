import time
import requests
import browser_cookie3
from typing import List, Dict

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

def _get_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(_HEADERS)
    # Try Firefox first, then Chrome
    for loader in (browser_cookie3.firefox, browser_cookie3.chrome):
        try:
            jar = loader(domain_name=".reddit.com")
            session.cookies.update(jar)
            break
        except Exception:
            continue
    return session

def _json_url(reddit_url: str) -> str:
    url = reddit_url.rstrip("/")
    if not url.endswith(".json"):
        url += ".json"
    return url

def _get(session: requests.Session, url: str, params: dict = None) -> dict:
    resp = session.get(url, params=params, timeout=15)
    resp.raise_for_status()
    time.sleep(0.5)  # polite rate-limit
    return resp.json()

class RedditClient:
    def __init__(self):
        self._session = _get_session()

    def fetch_thread(self, url: str) -> Dict:
        data = _get(self._session, _json_url(url))
        post_data = data[0]["data"]["children"][0]["data"]
        comments_listing = data[1]["data"]["children"]

        thread = {
            "title": post_data["title"],
            "id": post_data["id"],
            "url": post_data["url"],
            "comments": [],
        }

        self._collect_comments(comments_listing, thread["comments"])
        return thread

    def _collect_comments(self, children: list, out: list):
        for child in children:
            if child["kind"] != "t1":
                continue
            c = child["data"]
            out.append({
                "id": c.get("id"),
                "author": c.get("author"),
                "text": c.get("body", ""),
                "parent_id": c.get("parent_id"),
                "score": c.get("score", 0),
                "created_utc": c.get("created_utc"),
            })
            replies = c.get("replies")
            if isinstance(replies, dict):
                self._collect_comments(
                    replies["data"]["children"], out
                )

    def search_and_fetch(self, query: str, subreddit: str = "all", limit: int = 5) -> List[Dict]:
        params = {"q": query, "limit": limit, "type": "link"}
        if subreddit != "all":
            base = f"https://www.reddit.com/r/{subreddit}/search.json"
            params["restrict_sr"] = 1
        else:
            base = "https://www.reddit.com/search.json"

        data = _get(self._session, base, params=params)
        results = []
        for post in data["data"]["children"]:
            thread_url = "https://www.reddit.com" + post["data"]["permalink"]
            results.append(self.fetch_thread(thread_url))
        return results
