"""Step 0.3 prerequisite: fetch every gold-A evidence URL once and store the raw response in the cache."""
import datetime as dt
import json
import re
import sqlite3
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36 genre-sparsity-research")
URL_RE = re.compile(r"https?://[^\s|]+")


def key(url):
    return json.dumps([url, {"_purpose": "evidence_page"}, None], sort_keys=True, ensure_ascii=False)


def evidence_urls():
    e = pd.read_csv(ROOT / "data" / "interim" / "goldA_evidence.csv")
    m = pd.read_csv(ROOT / "data" / "raw" / "goldA_manual_evidence.csv")
    urls = {u.rstrip(".,;)") for s in e.evidence.dropna() for u in URL_RE.findall(s)}
    return sorted(urls | set(m.url.dropna()))


def main():
    db = sqlite3.connect(ROOT / "data" / "interim" / "cache.sqlite", timeout=120)
    out = ROOT / "results" / "gold_b"
    out.mkdir(parents=True, exist_ok=True)
    log = []
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en;q=0.9,*;q=0.5"})
    for i, url in enumerate(evidence_urls(), 1):
        row = db.execute("select status, length(body) from r where k=?", (key(url),)).fetchone()
        if row is None:
            try:
                r = s.get(url, timeout=30)
                status, body = r.status_code, r.text
            except Exception as ex:
                status, body = -1, repr(ex)
            db.execute("insert or replace into r values (?,?,?,?)",
                       (key(url), status, body, dt.datetime.now(dt.timezone.utc).isoformat()))
            db.commit()
            row = (status, len(body))
            time.sleep(1)
        log.append(dict(url=url, status=row[0], bytes=row[1]))
        if i % 20 == 0:
            print(i)
    L = pd.DataFrame(log)
    L.to_csv(out / "evidence_fetch_log.csv", index=False)
    print(L.status.value_counts().to_dict(), "of", len(L))


if __name__ == "__main__":
    main()
