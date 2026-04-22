import time
import requests
import browser_cookie3

SUBREDDITS = ["rust", "portugal", "java", "localLLaMA"]
SORTS = ["new", "top", "hot", "rising"]
TARGET_TOTAL = 100_000
OUT_FILE = "thread_urls.txt"

def get_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json",
    })
    for loader in (browser_cookie3.firefox, browser_cookie3.chrome):
        try:
            session.cookies.update(loader(domain_name=".reddit.com"))
            break
        except Exception:
            continue
    return session

def fetch_paginated(session, subreddit, sort, seen, target):
    """Paginate through a subreddit/sort until target urls collected or no more pages."""
    collected = []
    after = None
    params_base = {"limit": 100, "count": 0}
    if sort == "top":
        params_base["t"] = "all"

    url = f"https://www.reddit.com/r/{subreddit}/{sort}.json"
    page = 0

    while len(collected) < target:
        params = {**params_base, "count": page * 100}
        if after:
            params["after"] = after

        try:
            resp = session.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                print("  rate limited, sleeping 30s...")
                time.sleep(30)
                continue
            resp.raise_for_status()
        except Exception as e:
            print(f"  error: {e}, stopping pagination")
            break

        data = resp.json()["data"]
        children = data["children"]
        if not children:
            break

        for p in children:
            d = p["data"]
            permalink = "https://www.reddit.com" + d["permalink"]
            if permalink not in seen:
                seen.add(permalink)
                collected.append(permalink)

        after = data.get("after")
        page += 1
        print(f"  r/{subreddit}/{sort} page {page} — +{len(children)} (subtotal {len(collected)})")

        if not after:
            break

        time.sleep(1.5)

    return collected

def main():
    session = get_session()
    seen = set()
    all_urls = []

    target_per_combo = TARGET_TOTAL // (len(SUBREDDITS) * len(SORTS))

    for sub in SUBREDDITS:
        for sort in SORTS:
            if len(all_urls) >= TARGET_TOTAL:
                break
            print(f"\nFetching r/{sub}/{sort} (target ~{target_per_combo} urls)...")
            urls = fetch_paginated(session, sub, sort, seen, target_per_combo)
            all_urls.extend(urls)
            print(f"  => {len(urls)} collected | total so far: {len(all_urls)}")

            # Save incrementally in case of interruption
            with open(OUT_FILE, "w") as f:
                f.write("\n".join(all_urls) + "\n")

    print(f"\nDone. Saved {len(all_urls)} unique URLs to {OUT_FILE}")

if __name__ == "__main__":
    main()
