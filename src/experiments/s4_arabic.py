"""Step 0.1 / sensitivity S4: Arabic-script names for Mahraganat artists, then MusicBrainz + Deezer re-matching.
Self-contained except for enrich.Http (project HTTP client: MB User-Agent with contact, rate limits, cache)."""
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "corpus"))
from enrich import Http  # noqa: E402

OUT = ROOT / "results" / "S4"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
PANEL = ["deepseek/deepseek-v4-pro", "qwen/qwen4-max", "x-ai/grok-4.7"]
CASE = "Mahraganat"
SYSTEM = ("You give the Arabic-script spelling of an Egyptian music artist's name as it is written in Egyptian media "
          "and on the artist's own pages. Reply with JSON only: {\"arabic_names\": [\"...\"]} (most common first, at most 3). "
          "If you do not know the artist, return {\"arabic_names\": []}.")


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k and os.environ.get("LIVE_CALLS"):
        raise SystemExit("set OPENROUTER_API_KEY")
    return k  # empty offline: only cached answers are used


def ar_norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub("[أإآ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    return " ".join(re.sub(r"[^\w\s]", " ", s).split()).casefold()


def last_json(text):
    dec, found, i = json.JSONDecoder(), None, 0
    text = text or ""
    while (i := text.find("{", i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, i)
            found = obj if isinstance(obj, dict) else found
        except json.JSONDecodeError:
            i += 1
    return found


def ask(h, key, model, name):
    """Cached through enrich.Http's sqlite table (same key format), POST body = request."""
    k = json.dumps([OPENROUTER, {"model": model, "purpose": "s4_arabic"}, name], sort_keys=True, ensure_ascii=False)
    row = h.db.execute("select status, body from r where k=?", (k,)).fetchone()
    if not row and not os.environ.get("LIVE_CALLS"):
        return []
    if not row:
        payload = dict(model=model, temperature=0, seed=1, max_tokens=4000, response_format={"type": "json_object"},
                       messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Artist: {name} (Egypt, mahraganat)"}])
        req = urllib.request.Request(OPENROUTER, data=json.dumps(payload).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        body = urllib.request.urlopen(req, timeout=180).read().decode()
        import datetime as dt
        h.db.execute("insert or replace into r values (?,?,?,?)", (k, 200, body, dt.datetime.now(dt.timezone.utc).isoformat()))
        h.db.commit()
        row = (200, body)
    d = json.loads(row[1])
    p = last_json(d["choices"][0]["message"].get("content")) or {}
    return [n for n in p.get("arabic_names", []) if isinstance(n, str) and re.search("[؀-ۿ]", n)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h = Http(ROOT / "data" / "interim" / "cache.sqlite")
    key = api_key()
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    A = A[A.gold_a & (A.case == CASE)]

    names = []
    for _, a in A.iterrows():
        votes = Counter()
        shown = {}
        per_model = {}
        for m in PANEL:
            got = ask(h, key, m, a["name"])
            per_model[m] = got
            for n in {ar_norm(x): x for x in got}.items():
                votes[n[0]] += 1
                shown.setdefault(n[0], n[1])
        acc = [shown[n] for n, v in votes.items() if v >= 2]
        names.append(dict(artist_id=a.artist_id, name=a["name"], id_status=a.id_status, accepted=" | ".join(acc),
                          **{m.split("/")[1]: " | ".join(per_model[m]) for m in PANEL}))
    N = pd.DataFrame(names)
    N.to_csv(OUT / "arabic_names.csv", index=False, encoding="utf-8")

    rows = []
    for _, r in N.iterrows():
        for an in [x for x in r.accepted.split(" | ") if x]:
            d = h.get("https://musicbrainz.org/ws/2/artist", {"query": f'artist:"{an}" OR alias:"{an}"', "limit": 10, "fmt": "json"}) or {}
            for c in d.get("artists", []):
                nm = [c.get("name", "")] + [x.get("name", "") for x in c.get("aliases", [])]
                ok_name = ar_norm(an) in {ar_norm(x) for x in nm}
                ok_area = c.get("country") in (None, "EG") and (c.get("area") or {}).get("name") in (None, "Egypt", "Cairo", "Alexandria")
                if ok_name and ok_area:
                    rows.append(dict(artist_id=r.artist_id, name=r["name"], arabic=an, source="musicbrainz", id=c["id"],
                                     matched_name=c.get("name"), score=c.get("score")))
            z = h.get("https://api.deezer.com/search/artist", {"q": an, "limit": 10}) or {}
            for c in z.get("data", []):
                if ar_norm(c.get("name", "")) == ar_norm(an):
                    rows.append(dict(artist_id=r.artist_id, name=r["name"], arabic=an, source="deezer", id=c["id"],
                                     matched_name=c.get("name"), score=c.get("nb_fan")))
    M = pd.DataFrame(rows, columns=["artist_id", "name", "arabic", "source", "id", "matched_name", "score"]).drop_duplicates(["artist_id", "source", "id"])
    dens = []
    for _, m in M[M.source == "musicbrainz"].iterrows():
        d = h.get(f"https://musicbrainz.org/ws/2/artist/{m.id}", {"inc": "tags+genres+url-rels+artist-rels+label-rels", "fmt": "json"}) or {}
        dens.append(dict(artist_id=m.artist_id, mbid=m.id, n_mb_tags=len(d.get("tags", [])), n_mb_genres=len(d.get("genres", [])),
                         n_mb_relations=len(d.get("relations", [])),
                         has_wikidata=any("wikidata" in (x.get("url") or {}).get("resource", "") for x in d.get("relations", []))))
    M.to_csv(OUT / "matches.csv", index=False, encoding="utf-8")
    D = pd.DataFrame(dens, columns=["artist_id", "mbid", "n_mb_tags", "n_mb_genres", "n_mb_relations", "has_wikidata"])
    D.to_csv(OUT / "new_mb_records.csv", index=False)

    before = dict(mbid=int(A.mbid.notna().sum()), deezer=int(A.deezer_id.notna().sum()))
    new_mb = set(D.artist_id) - set(A[A.mbid.notna()].artist_id)
    new_dz = set(M[M.source == "deezer"].artist_id) - set(A[A.deezer_id.notna()].artist_id)
    cov = pd.DataFrame([
        dict(indicator="MBID", before=before["mbid"], after=before["mbid"] + len(new_mb), n=len(A)),
        dict(indicator="Deezer page", before=before["deezer"], after=before["deezer"] + len(new_dz), n=len(A)),
        dict(indicator=">=1 MB tag (new MBIDs)", before=None, after=int((D.groupby("artist_id").n_mb_tags.max() > 0).sum()), n=len(A)),
        dict(indicator=">=1 MB genre (new MBIDs)", before=None, after=int((D.groupby("artist_id").n_mb_genres.max() > 0).sum()), n=len(A)),
        dict(indicator="Wikidata (new MBIDs)", before=None, after=int(D.groupby("artist_id").has_wikidata.max().sum()) if len(D) else 0, n=len(A)),
    ])
    cov.to_csv(OUT / "coverage_before_after.csv", index=False)
    print(N[["name", "accepted"]].to_string(index=False))
    print(M.groupby("source").artist_id.nunique().to_dict())
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
