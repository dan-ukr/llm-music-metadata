"""E4: LLM annotator. Can an LLM name the scene, with (mode b) and without (mode a) a MusicBrainz record? Self-contained."""
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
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
OUT = ROOT / "results" / "E4"
CACHE = ROOT / "data" / "interim" / "cache.sqlite"
LOCK = threading.Lock()
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
WIKIDATA = "https://www.wikidata.org/w/api.php"
MODELS = ["openai/gpt-5.4-mini", "anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash", "mistralai/mistral-large-4-0"]
REPS = 3
MAX_TOKENS = 3000
MODEL_PARAMS = {"mistralai/mistral-large-4-0": {"reasoning": {"effort": "low"}}}
CONTROL = "Amapiano (control)"
CASES = ["Amapiano (control)", "Neoperreo", "Kyiv techno/rave (Ukrainian artists only)", "Asian Underground", "Mahraganat"]
GENRE_CLASSES = {"Q188451", "Q2088357", "Q1792379", "Q24262588", "Q115484611", "Q6497510"}
BROAD = ["electronic", "electronic dance music", "electronica", "dance", "dance pop", "house", "deep house",
         "tech house", "techno", "minimal techno", "acid techno", "industrial techno", "hard techno", "trance",
         "ambient", "experimental", "idm", "breakbeat", "drum and bass", "dubstep", "bass", "dub", "trip hop",
         "downtempo", "hip hop", "rap", "trap", "latin trap", "pop", "world", "african", "arabic", "arabic pop",
         "latin", "latin pop", "reggaeton", "urban", "r&b", "contemporary r&b", "soul", "funk", "jazz", "rock",
         "indie", "alternative", "folk", "club", "afrobeats", "afro house", "kwaito", "shaabi", "chaabi",
         "bhangra", "asian", "indian", "bollywood"]
DEV_ARTISTS = ["DJ Lag", "Distruction Boyz", "Rudeboyz", "DJ Rashad", "RP Boo", "Jlin", "DJ Marfox", "Nídia",
               "DJ Nigga Fox", "MC Bin Laden", "DJ Polo", "Buraka Som Sistema", "DJ Sliink", "UNiiQU3", "Nozinja",
               "Tshetsha Boys", "Jay Mitta", "Sisso", "Damas Gratis", "DJ Love (budots)"]

SYSTEM = """You are a music expert. For the music artist given, say which genres and which specific music scene the artist belongs to.
Answer from your own knowledge. If you do not know this specific artist, set "known" to false and do not guess facts.
Reply with JSON only, exactly this shape:
{"genres": ["<up to 5 genre names, most specific first>"], "scene": "<the most specific named scene, movement or microgenre the artist is part of, or null>", "known": true or false, "facts": {"country": "<country of origin or null>", "active_from": <first year active as a number, or null>, "associated_acts": ["<names>"]}}"""


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())


class Cache:
    def __init__(self):
        self.db = sqlite3.connect(CACHE, check_same_thread=False, timeout=120)

    @staticmethod
    def key(url, params, body=None):
        return json.dumps([url, params, body], sort_keys=True, ensure_ascii=False)

    def get(self, k):
        with LOCK:
            return self.db.execute("select status, body from r where k=?", (k,)).fetchone()

    def put(self, k, status, body):
        with LOCK:
            self.db.execute("insert or replace into r values (?,?,?,?)", (k, status, body, dt.datetime.now(dt.timezone.utc).isoformat()))
            self.db.commit()

    def get_json(self, url, params):
        k = self.key(url, params)
        row = self.get(k)
        if row:
            return json.loads(row[1]) if row[0] == 200 else None
        req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "genre-sparsity-research/1.0 (genre mapping)"})
        with polite_open(req) as r:
            body = r.read().decode()
        self.put(k, 200, body)
        time.sleep(0.3)
        return json.loads(body)


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k and os.environ.get("LIVE_CALLS"):
        raise SystemExit("set OPENROUTER_API_KEY")
    return k  # empty offline: only cached answers are used


def llm_call(key, model, user, seed):
    payload = dict(model=model, temperature=0, seed=seed, max_tokens=MAX_TOKENS, response_format={"type": "json_object"},
                   messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                   **MODEL_PARAMS.get(model, {}))
    req = urllib.request.Request(OPENROUTER, data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return 200, r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(5 * 2 ** attempt)
                continue
            return e.code, e.read().decode(errors="replace")
        except Exception as e:
            if attempt < 4:
                time.sleep(5 * 2 ** attempt)
                continue
            return -1, repr(e)


def parse_json(text):
    """The LAST complete top-level JSON object in the text (some models write prose first, or a corrected"""
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    dec, found, i = json.JSONDecoder(), None, 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return found
        try:
            obj, end = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                found = obj
            i = end
        except json.JSONDecodeError:
            i += 1


def run_calls(cache, jobs, key, workers=16):
    """jobs: list of (job_id, model, user, seed). Returns {job_id: body} for status 200."""
    res, todo = {}, []
    for jid, model, user, seed in jobs:
        k = Cache.key(OPENROUTER, {"model": model, "seed": seed, "temperature": 0, "system": SYSTEM,
                                   "max_tokens": MAX_TOKENS, **MODEL_PARAMS.get(model, {})}, user)
        row = cache.get(k)
        if row and row[0] == 200:
            res[jid] = row[1]
        else:
            todo.append((jid, model, user, seed, k))
    print(f"calls: {len(jobs)} total, {len(todo)} live", flush=True)
    if todo and not os.environ.get("LIVE_CALLS"):
        print(f"offline: {len(todo)} uncached LLM calls skipped (set LIVE_CALLS=1 to make them)", flush=True)
        todo = []
    budget = float(os.environ.get("E4_BUDGET_USD", "9"))
    spent = 0.0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(llm_call, key, m, u, s): (jid, k) for jid, m, u, s, k in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            jid, k = futs[f]
            status, body = f.result()
            cache.put(k, status, body)
            if status == 200:
                res[jid] = body
                try:
                    spent += float((json.loads(body).get("usage") or {}).get("cost") or 0)
                except Exception:
                    pass
            if spent > budget:
                for g in futs:
                    g.cancel()
                raise SystemExit(f"STOPPED: new spend ${spent:.2f} exceeded E4_BUDGET_USD=${budget}")
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}  spent ${spent:.2f}", flush=True)
    print(f"new spend this run: ${spent:.2f}", flush=True)
    return res


def mb_record(a):
    if pd.isna(a.mb_artist):
        return None
    rec = {"type": a.mb_type, "country": a.mb_country, "area": a.mb_area, "begin": a.mb_begin,
           "tags": a.mb_tags, "genres": a.mb_genres,
           "relations": {k.replace("mb_rels_", ""): int(a[k]) for k in a.index if k.startswith("mb_rels_") and pd.notna(a[k])}}
    return {k: v for k, v in rec.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}


def user_msg(name, mode, rec):
    if mode == "a":
        return f"Artist: {name}"
    return f"Artist: {name}\nMusicBrainz record: " + (json.dumps(rec, ensure_ascii=False) if rec else "none")


def wikidata_qid(cache, label):
    hits = (cache.get_json(WIKIDATA, {"action": "wbsearchentities", "format": "json", "language": "en", "type": "item",
                                      "limit": 7, "search": label}) or {}).get("search", [])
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


def country_code(s):
    import pycountry
    if not s or not isinstance(s, str):
        return None
    t = s.strip()
    syn = {"uk": "GB", "united kingdom": "GB", "england": "GB", "scotland": "GB", "wales": "GB", "britain": "GB",
           "great britain": "GB", "usa": "US", "united states": "US", "us": "US", "puerto rico": "PR"}
    if t.casefold() in syn:
        return syn[t.casefold()]
    try:
        return pycountry.countries.lookup(t).alpha_2
    except LookupError:
        try:
            return pycountry.countries.search_fuzzy(t)[0].alpha_2
        except LookupError:
            return None


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_gap(x_case, x_ctrl, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x_case, x_ctrl = np.asarray(x_case, float), np.asarray(x_ctrl, float)
    if len(x_case) == 0 or len(x_ctrl) == 0:
        return np.nan, np.nan, np.nan
    d = [rng.choice(x_case, len(x_case)).mean() - rng.choice(x_ctrl, len(x_ctrl)).mean() for _ in range(n)]
    return x_case.mean() - x_ctrl.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def dev():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Cache()
    jobs = [(f"{m}|{n}", m, user_msg(n, "a", None), 1) for n in DEV_ARTISTS for m in MODELS]
    res = run_calls(cache, jobs, api_key())
    cost, ok = {}, {}
    with open(OUT / "dev_outputs.jsonl", "w", encoding="utf-8") as fh:
        for jid, body in sorted(res.items()):
            m, n = jid.split("|", 1)
            d = json.loads(body)
            content = d["choices"][0]["message"].get("content")
            p = parse_json(content)
            valid = isinstance(p, dict) and {"genres", "scene", "known", "facts"} <= set(p)
            ok.setdefault(m, []).append(valid)
            cost[m] = cost.get(m, 0) + float((d.get("usage") or {}).get("cost") or 0)
            fh.write(json.dumps(dict(model=m, artist=n, parsed=p, valid=valid, content=content), ensure_ascii=False) + "\n")
            print(f"{m:32s} {n:20s} {json.dumps(p, ensure_ascii=False)[:150] if p else str(content)[:150]}")
    print({m: f"{sum(v)}/{len(v)} valid" for m, v in ok.items()})
    print("dev cost USD:", {m: round(c, 4) for m, c in cost.items()})


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Cache()
    G = pd.read_excel(ROOT / "data" / "interim" / "corpus.xlsx", sheet_name="Artists_goldA")
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    A = A[A.gold_a].merge(G, left_on=["case", "name"], right_on=["case", "artist"], how="left")
    order = A.artist_id.tolist()
    random.Random(0).shuffle(order)
    A = A.set_index("artist_id").loc[order]

    jobs = []
    for aid, a in A.iterrows():
        rec = mb_record(a)
        for mode in ("a", "b"):
            msg = user_msg(a["name"], mode, rec)
            for m in MODELS:
                for rep in range(1, REPS + 1):
                    jobs.append((f"{aid}|{mode}|{m}|{rep}", m, msg, rep))
    res = run_calls(cache, jobs, api_key())

    rows, cost = [], {}
    with open(OUT / "raw_outputs.jsonl", "w", encoding="utf-8") as fh:
        for jid, body in res.items():
            aid, mode, m, rep = jid.split("|")
            d = json.loads(body)
            content = d["choices"][0]["message"].get("content")
            p = parse_json(content)
            cost[m] = cost.get(m, 0) + float((d.get("usage") or {}).get("cost") or 0)
            fh.write(json.dumps(dict(artist_id=aid, mode=mode, model=m, rep=int(rep), model_returned=d.get("model"),
                                     parsed=p, content=content, usage=d.get("usage"),
                                     date=time.strftime("%Y-%m-%d")), ensure_ascii=False) + "\n")
            p = p if isinstance(p, dict) else {}
            facts = p.get("facts") if isinstance(p.get("facts"), dict) else {}
            genres = [g for g in (p.get("genres") or []) if isinstance(g, str)][:5]
            rows.append(dict(artist_id=aid, mode=mode, model=m, rep=int(rep), parsed=bool(p),
                             known=p.get("known") is True, scene=p.get("scene") if isinstance(p.get("scene"), str) else None,
                             genres=genres, country=facts.get("country"), active_from=facts.get("active_from")))
    R = pd.DataFrame(rows)
    print("responses:", len(R), "of", len(jobs), "| unparsed:", int((~R.parsed).sum()))
    print("cost USD:", {m: round(c, 3) for m, c in cost.items()})

    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id")
    broad_n = {norm(b) for b in BROAD}
    broad_q = {q for q in (wikidata_qid(cache, b) for b in BROAD) if q}
    GB["norm"] = GB.label.map(norm)
    GB["relevant"] = ~(GB.norm.isin(broad_n) | GB.ontology_id.isin(broad_q))
    gold_rel = {aid: g[g.relevant] for aid, g in GB.groupby("artist_id")}
    # amendment A7: match against Wikidata labels + aliases of each relevant gold concept
    gq = sorted({q for g in gold_rel.values() for q in g.ontology_id.dropna()})
    names_of = {}
    for i in range(0, len(gq), 40):
        ents = (cache.get_json(WIKIDATA, {"action": "wbgetentities", "format": "json", "ids": "|".join(gq[i:i + 40]),
                                          "props": "labels|aliases"}) or {}).get("entities", {})
        for q, e in ents.items():
            names_of[q] = {norm(v["value"]) for v in e.get("labels", {}).values()} |                           {norm(a["value"]) for al in e.get("aliases", {}).values() for a in al}
    gold_names = {aid: {n for _, r in g.iterrows() for n in ({r.norm} | names_of.get(r.ontology_id, set())) if n}
                  for aid, g in gold_rel.items()}
    pd.DataFrame([dict(qid=q, names=" | ".join(sorted(v))) for q, v in names_of.items()]).to_csv(
        OUT / "label_map.csv", index=False, encoding="utf-8")

    def hits(aid, labels):
        names = gold_names.get(aid)
        if not names:
            return False
        for s in labels:
            ns = norm(re.sub(r"\([^)]*\)", " ", s))
            if ns in names:
                return True
            # amendment A2: whole-word containment of a specific gold name
            if any(len(n) >= 4 and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", ns) for n in names):
                return True
        return False

    R["top1"] = [hits(a, [s] if s else []) for a, s in zip(R.artist_id, R.scene)]
    R["anyk"] = [hits(a, ([s] if s else []) + gs) for a, s, gs in zip(R.artist_id, R.scene, R.genres)]
    R["abstain"] = (~R.known) | (R.scene.isna() & (R.genres.str.len() == 0))
    R["case"] = R.artist_id.map(A.case)
    R["labelled"] = R.artist_id.map(ST.status) == "labelled"
    R["has_relevant_gold"] = R.artist_id.map(lambda a: a in gold_rel and len(gold_rel[a]) > 0)
    R["has_mbid"] = R.artist_id.map(A.mb_artist.notna())

    mbc = A.mb_country.to_dict()
    mbt = A.mb_type.to_dict()
    mbb = {k: (int(str(v)[:4]) if pd.notna(v) and str(v)[:4].isdigit() else None) for k, v in A.mb_begin.items()}

    def contra(r):
        if not r.known:
            return np.nan
        checks, bad = 0, False
        cc, mc = country_code(r.country), mbc.get(r.artist_id)
        if isinstance(mc, str) and cc:
            checks += 1
            bad |= cc != mc
        try:
            y = int(str(r.active_from)[:4]) if r.active_from not in (None, "", "null") else None
        except ValueError:
            y = None
        # post-hoc fix: MB 'begin' is the birth date for a Person, so the year check applies to Groups only
        if y and mbb.get(r.artist_id) and mbt.get(r.artist_id) == "Group":
            checks += 1
            bad |= abs(y - mbb[r.artist_id]) > 2
        return float(bad) if checks else np.nan
    R["contradiction"] = R.apply(contra, axis=1)
    R.drop(columns=["genres"]).to_csv(OUT / "responses_scored.csv", index=False, encoding="utf-8")

    agg = R.groupby(["artist_id", "mode", "model"]).agg(
        case=("case", "first"), labelled=("labelled", "first"), has_mbid=("has_mbid", "first"),
        top1=("top1", lambda s: s.sum() >= 2), anyk=("anyk", lambda s: s.sum() >= 2),
        abstain=("abstain", lambda s: s.sum() >= 2), known=("known", lambda s: s.sum() >= 2),
        contradiction=("contradiction", lambda s: np.nan if s.notna().sum() == 0 else float(s.mean() >= 0.5)),
        n_reps=("rep", "nunique")).reset_index()
    agg.to_csv(OUT / "artist_outcomes.csv", index=False)
    st = dict(run_date=time.strftime("%Y-%m-%d"),
              input_hash=hashlib.sha256((ROOT / "data" / "gold_b.csv").read_bytes()).hexdigest()[:12])

    acc, hal, gap = [], [], []
    for (m, mode), d in agg.groupby(["model", "mode"]):
        for case in CASES + ["ALL"]:
            c = d if case == "ALL" else d[d.case == case]
            lab = c[c.labelled]
            for subset, s in (("all", lab), ("with_mbid", lab[lab.has_mbid]), ("no_mbid", lab[~lab.has_mbid])):
                n = len(s)
                k1, kk = int(s.top1.sum()), int(s.anyk.sum())
                acc.append(dict(model=m, mode=mode, case=case, subset=subset, n_artists=len(c),
                                n_uncertain=int((~c.labelled).sum()), n=n,
                                top1=k1 / n if n else np.nan, top1_ci=wilson(k1, n),
                                any_k=kk / n if n else np.nan, any_k_ci=wilson(kk, n),
                                abstention=s.abstain.mean() if n else np.nan))
            h = c[c.contradiction.notna()]
            kh = int(h.contradiction.sum())
            hal.append(dict(model=m, mode=mode, case=case, n_checkable=len(h), n_contradicting=kh,
                            hallucination_rate=kh / len(h) if len(h) else np.nan, ci=wilson(kh, len(h)),
                            known_rate=c.known.mean() if len(c) else np.nan))
        ctrl = d[(d.case == CONTROL) & d.labelled]
        ctrl_h = d[(d.case == CONTROL) & d.contradiction.notna()]
        for case in CASES[1:]:
            c = d[(d.case == case) & d.labelled]
            g1 = boot_gap(c.anyk, ctrl.anyk)
            ch = d[(d.case == case) & d.contradiction.notna()]
            g2 = boot_gap(ch.contradiction, ctrl_h.contradiction)
            gap.append(dict(model=m, mode=mode, case=case, acc_gap_vs_control=g1[0], acc_gap_ci_low=g1[1], acc_gap_ci_high=g1[2],
                            halluc_gap_vs_control=g2[0], halluc_gap_ci_low=g2[1], halluc_gap_ci_high=g2[2]))
    AC = pd.DataFrame(acc).assign(**st)
    AC.to_csv(OUT / "accuracy.csv", index=False)
    pd.DataFrame(hal).assign(**st).to_csv(OUT / "hallucination.csv", index=False)
    pd.DataFrame(gap).assign(**st).to_csv(OUT / "case_gap.csv", index=False)
    byrep = R[R.labelled].groupby(["model", "mode", "rep", "case"]).agg(n=("anyk", "size"), top1=("top1", "mean"),
                                                                         any_k=("anyk", "mean"), abstention=("abstain", "mean"))
    byrep.reset_index().assign(**st).to_csv(OUT / "accuracy_by_rep.csv", index=False)
    print(AC[AC.subset == "all"].pivot_table(index=["model", "mode"], columns="case", values="any_k").round(2).to_string())


if __name__ == "__main__":
    {"dev": dev, "run": run}[sys.argv[1]]()
