"""E2: baseline labels and failure taxonomy. Self-contained; reads the cache, data/artists.csv, data/gold_b.csv."""
import hashlib
import json
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def polite_open(req, tries=8):
    """urlopen with backoff on 429/5xx (Wikidata rate-limits bursts); honours Retry-After."""
    import urllib.error
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(float(e.headers.get("Retry-After") or 0) or 3 * 2 ** attempt)
                continue
            raise

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "E2"
CACHE = ROOT / "data" / "interim" / "cache.sqlite"
WIKIDATA = "https://www.wikidata.org/w/api.php"
GENRE_CLASSES = {"Q188451", "Q2088357", "Q1792379", "Q24262588", "Q115484611", "Q6497510"}
MUZEEGLOT_LANGS = {"en", "es", "fr", "nl", "cs", "ja"}
BROAD = ["electronic", "electronic dance music", "electronica", "dance", "dance pop", "house", "deep house",
         "tech house", "techno", "minimal techno", "acid techno", "industrial techno", "hard techno", "trance",
         "ambient", "experimental", "idm", "breakbeat", "drum and bass", "dubstep", "bass", "dub", "trip hop",
         "downtempo", "hip hop", "rap", "trap", "latin trap", "pop", "world", "african", "arabic", "arabic pop",
         "latin", "latin pop", "reggaeton", "urban", "r&b", "contemporary r&b", "soul", "funk", "jazz", "rock",
         "indie", "alternative", "folk", "club", "afrobeats", "afro house", "kwaito", "shaabi", "chaabi",
         "bhangra", "asian", "indian", "bollywood"]
CASES = ["Amapiano (control)", "Neoperreo", "Kyiv techno/rave (Ukrainian artists only)", "Asian Underground", "Mahraganat"]


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())


def script_of(s):
    for ch in str(s):
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN"):
                continue
            return {"CYRILLIC": "cyrl", "ARABIC": "arab", "DEVANAGARI": "deva", "BENGALI": "beng",
                    "CJK": "hani", "HIRAGANA": "jpan", "KATAKANA": "jpan", "HANGUL": "kore"}.get(name.split()[0], "other")
    return "latn"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def stamp(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes() if Path(p).stat().st_size < 50e6 else str(Path(p).stat().st_mtime_ns).encode())
    return dict(run_date=time.strftime("%Y-%m-%d"), input_hash=h.hexdigest()[:12])


class Cache:
    def __init__(self):
        self.db = sqlite3.connect(CACHE, timeout=120)

    def get_json(self, url, params):
        k = json.dumps([url, params, None], sort_keys=True, ensure_ascii=False)
        row = self.db.execute("select status, body from r where k=?", (k,)).fetchone()
        if row:
            return json.loads(row[1]) if row[0] == 200 else None
        req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "genre-sparsity-research/1.0 (genre mapping)"})
        with polite_open(req) as r:
            body = r.read().decode()
        import datetime as dt
        self.db.execute("insert or replace into r values (?,?,?,?)", (k, 200, body, dt.datetime.now(dt.timezone.utc).isoformat()))
        self.db.commit()
        time.sleep(0.5)
        return json.loads(body)


def wikidata_qid(cache, label):
    """Same mapping as src/experiments/gold_b.py: first en search hit that is a music genre (one hop)."""
    hits = cache.get_json(WIKIDATA, {"action": "wbsearchentities", "format": "json", "language": "en", "type": "item",
                                     "limit": 7, "search": label}) or {}
    hits = hits.get("search", [])
    if not hits:
        return None
    ents = (cache.get_json(WIKIDATA, {"action": "wbgetentities", "format": "json", "ids": "|".join(h["id"] for h in hits),
                                      "props": "claims|labels", "languages": "en"}) or {}).get("entities", {})
    for h in hits:
        cl = ents.get(h["id"], {}).get("claims", {})
        cls = {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for p in ("P31", "P279") for c in cl.get(p, [])}
        if cls & GENRE_CLASSES:
            return h["id"]
    return None


def source_table():
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    G = pd.read_excel(ROOT / "data" / "interim" / "corpus.xlsx", sheet_name="Artists_goldA").assign(gold_a=True)
    E = pd.read_excel(ROOT / "data" / "interim" / "enriched.xlsx", sheet_name="Artists").assign(gold_a=False)
    src = pd.concat([G, E]).drop_duplicates(["case", "artist", "gold_a"])
    return A.merge(src, left_on=["case", "name", "gold_a"], right_on=["case", "artist", "gold_a"], how="left")


def inventory():
    OUT.mkdir(parents=True, exist_ok=True)
    D = source_table()
    db = sqlite3.connect(CACHE, timeout=120)
    wd = {}
    for (body,) in db.execute("select body from r where k like '%wikidata.org%wbgetentities%' and status=200"):
        for qid, e in json.loads(body).get("entities", {}).items():
            cur = wd.setdefault(qid, {})
            for part in ("claims", "labels"):
                if part in e and part not in cur:
                    cur[part] = e[part]
    dz = {}
    for (body,) in db.execute("select body from r where k like '%api.deezer.com/album/%' and status=200"):
        a = json.loads(body)
        if "id" not in a or "genres" not in a:
            continue
        names = {g["id"]: g["name"] for g in a["genres"].get("data", [])}
        for who in [a.get("artist") or {}] + a.get("contributors", []):
            if who.get("id"):
                dz.setdefault(who["id"], {})[a["id"]] = names

    rows = []
    def add(a, source, language, label, label_id="", weight=1):
        rows.append(dict(artist_id=a.artist_id, case=a.case, gold_a=a.gold_a, id_status=a.id_status, source=source,
                         language=language, label=label, label_id=label_id, weight=weight))

    for _, a in D.iterrows():
        if pd.notna(a.mbid):
            for t in str(a.mb_tags).split("; ") if pd.notna(a.mb_tags) else []:
                name, _, cnt = t.rpartition(":")
                sc = script_of(name)
                add(a, "mb_tag", "und" if sc == "latn" else sc, name, weight=int(cnt) if cnt.lstrip("-").isdigit() else 1)
            for g in str(a.mb_genres).split("; ") if pd.notna(a.mb_genres) else []:
                add(a, "mb_genre", "en", g)
        if pd.notna(a.wikidata_qid):
            claims = wd.get(a.wikidata_qid, {}).get("claims", {})
            gids = [c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in claims.get("P136", [])]
            for gid in filter(None, gids):
                for lang, lab in wd.get(gid, {}).get("labels", {}).items():
                    add(a, "wikidata_genre", lang, lab["value"], gid)
        if pd.notna(a.deezer_id):
            albums = {**dz.get(int(a.deezer_id), {}), **(dz.get(int(a.deezer_alt_id), {}) if pd.notna(a.deezer_alt_id) else {})}
            cnt = Counter((gid, name) for g in albums.values() for gid, name in g.items())
            for (gid, name), n in cnt.items():
                add(a, "deezer_album_genre", "it", name, gid, n)

    L = pd.DataFrame(rows)
    L.assign(**stamp(ROOT / "data" / "artists.csv")).to_csv(OUT / "labels.csv", index=False, encoding="utf-8")
    g = L[L.gold_a]
    n_art = D[D.gold_a].groupby("case").size()
    per = g.groupby(["case", "source"]).artist_id.nunique().unstack(fill_value=0)
    per["any"] = g.groupby("case").artist_id.nunique()
    per["n"] = n_art
    per.to_csv(OUT / "inventory_coverage.csv")
    print(per.to_string())
    print("rows", len(L))


def classify():
    L = pd.read_csv(OUT / "labels.csv")
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv")
    oov_path = ROOT / "results" / "E3" / "oov_labels.csv"
    cache = Cache()

    broad_q = {q for q in (wikidata_qid(cache, b) for b in BROAD) if q}
    broad_n = {norm(b) for b in BROAD}

    qmap = {}
    for lab in L[L.source.isin(["mb_tag", "mb_genre"])].label.unique():
        qmap[lab] = wikidata_qid(cache, lab)
    L["qid"] = np.where(L.source == "wikidata_genre", L.label_id.astype(str), L.label.map(qmap))
    L.loc[L.qid.isin(["None", "nan", ""]), "qid"] = None
    L["norm"] = L.label.map(norm)
    L["broad"] = (L.source == "deezer_album_genre") | L.norm.isin(broad_n) | L.qid.isin(broad_q)
    broad_wd = set(L[(L.source == "wikidata_genre") & L.broad].qid)
    L.loc[L.qid.isin(broad_wd), "broad"] = True
    L["readable"] = L.qid.notna() | L.language.isin(MUZEEGLOT_LANGS | {"und"})

    GB["unit"] = GB.ontology_id.fillna("")
    GB["norm"] = GB.label.map(norm)
    GB["broad"] = GB.norm.isin(broad_n) | GB.unit.isin(broad_q)
    gold = {aid: g for aid, g in GB.groupby("artist_id")}

    def match(row):
        g = gold.get(row.artist_id)
        if g is None:
            return False, False
        hit = g[(g.unit != "") & (g.unit == row.qid)] if row.qid else g.iloc[0:0]
        hit = pd.concat([hit, g[g.norm == row.norm]])
        return len(hit) > 0, bool(len(hit) and (~hit.broad).any())

    m = L.apply(match, axis=1, result_type="expand")
    L["in_gold_b"], L["relevant"] = m[0], m[1] & ~L.broad
    L.to_csv(OUT / "labels_judged.csv", index=False, encoding="utf-8")

    oov = pd.read_csv(oov_path) if oov_path.exists() else None
    rows = []
    for _, s in ST.iterrows():
        a = L[L.artist_id == s.artist_id]
        g = gold.get(s.artist_id)
        nb = a[~a.broad]
        rel = bool(a.relevant.any())
        cls = None
        if s.status == "labelled" and not rel:
            if len(nb[nb.readable & ~nb.in_gold_b]):
                cls = "colliding"
            elif len(nb) and not nb.readable.any():
                cls = "untranslated"
            elif len(a):
                cls = "coarse"
            else:
                cls = "absent"
        n_oov = None
        if oov is not None and len(a):
            o = oov[oov.artist_id == s.artist_id]
            n_oov = int((~o.in_vocab).sum()) if len(o) else None
        rows.append(dict(artist_id=s.artist_id, case=s.case, gold_a=s.gold_a, status=s.status,
                         n_labels=len(a), n_specific=len(nb), has_relevant_label=rel, failure_class=cls,
                         relevant_sources=";".join(sorted(a[a.relevant].source.unique())),
                         relevant_languages=";".join(sorted(a[a.relevant].language.astype(str).unique())),
                         n_labels_oov=n_oov))
    AO = pd.DataFrame(rows)
    A = pd.read_csv(ROOT / "data" / "artists.csv").set_index("artist_id")
    AO["id_status"] = AO.artist_id.map(A.id_status)
    AO.to_csv(OUT / "artist_outcomes.csv", index=False)

    st = stamp(OUT / "labels.csv", ROOT / "data" / "gold_b.csv")
    out, fail = [], []
    for pop, d in {"goldA": AO[AO.gold_a], "excluded": AO[~AO.gold_a],
                   "confirmed": AO[AO.gold_a & (AO.id_status == "confirmed")]}.items():
        for case in CASES:
            c = d[d.case == case]
            lab = c[c.status == "labelled"]
            k, n = int(lab.has_relevant_label.sum()), len(lab)
            lo, hi = wilson(k, n)
            out.append(dict(population=pop, case=case, n_artists=len(c), n_uncertain=int((c.status == "uncertain").sum()),
                            n_labelled=n, k_relevant=k, outcome_A=k / n if n else np.nan, ci_low=lo, ci_high=hi,
                            k_relevant_all=int(c.has_relevant_label.sum()),
                            outcome_A_over_all=c.has_relevant_label.mean() if len(c) else np.nan))
            fl = lab[~lab.has_relevant_label]
            for cl in ["colliding", "untranslated", "coarse", "absent"]:
                kk = int((fl.failure_class == cl).sum())
                fail.append(dict(population=pop, case=case, failure_class=cl, k=kk, n_failures=len(fl),
                                 share_of_failures=kk / len(fl) if len(fl) else np.nan,
                                 share_of_labelled=kk / n if n else np.nan))
    O = pd.DataFrame(out).assign(**st)
    F = pd.DataFrame(fail).assign(**st)
    O.to_csv(OUT / "outcomes.csv", index=False)
    F.to_csv(OUT / "failure_shares.csv", index=False)
    print(O[O.population == "goldA"][["case", "n_artists", "n_uncertain", "n_labelled", "k_relevant", "outcome_A", "ci_low", "ci_high"]].to_string(index=False))
    print(F[F.population == "goldA"].pivot(index="case", columns="failure_class", values="k").to_string())


def dilution():
    sys.path.insert(0, str(ROOT / "src" / "corpus"))
    from enrich import Http
    L = pd.read_csv(OUT / "labels_judged.csv")
    h = Http(CACHE)
    g = L[L.gold_a & L.source.isin(["mb_tag", "mb_genre"]) & L.broad]
    rows = []
    for lab, sub in g.groupby(g.label.str.casefold()):
        d = h.get("https://musicbrainz.org/ws/2/artist", {"query": f'tag:"{lab}"', "limit": 1, "fmt": "json"})
        total = (d or {}).get("count")
        for case, s in sub.groupby("case"):
            rows.append(dict(label=lab, case=case, scene_artists=s.artist_id.nunique(), mb_artists_with_tag=total,
                             share=s.artist_id.nunique() / total if total else np.nan))
    D = pd.DataFrame(rows).assign(**stamp(OUT / "labels_judged.csv"))
    D.to_csv(OUT / "dilution.csv", index=False)
    print(D.sort_values("mb_artists_with_tag", ascending=False).to_string(index=False))


if __name__ == "__main__":
    {"inventory": inventory, "classify": classify, "dilution": dilution}[sys.argv[1]]()
