"""Step 0.3: gold-B by an LLM panel (no human annotator; decision of 22 Nov 2026). Self-contained."""
import concurrent.futures as cf
import datetime as dt
import itertools
import json
import os
import re
import sqlite3
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup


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
OUT = ROOT / "results" / "gold_b"
CACHE = ROOT / "data" / "interim" / "cache.sqlite"
PANEL = ["deepseek/deepseek-v4-pro", "qwen/qwen4-max", "x-ai/grok-4.7"]
RUNS = 3
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
WIKIDATA = "https://www.wikidata.org/w/api.php"
GENRE_CLASSES = {"Q188451", "Q2088357", "Q1792379", "Q24262588", "Q115484611", "Q6497510"}
URL_RE = re.compile(r"https?://[^\s|]+")
WIKI_RE = re.compile(r"Wikipedia:\s*([a-z\-]+)\.wikipedia:\s*(.+?)(?:\s*\(mentions artist\))?\s*$")

SYSTEM = """You annotate the music genres of one artist for a research reference set.
Use ONLY the evidence passages given in the message. Do not use your own knowledge of the artist.

Return JSON only:
{"labels": [{"label": "<genre or scene name, in English as commonly written>", "level": "scene" | "genre", "evidence": ["E1", ...]}]}

Rules:
1. Every label must be supported by at least one cited passage that explicitly connects this artist (or a release, event, compilation or show the artist is part of) to that genre or scene.
2. level "scene": a named local scene, microgenre or movement that distinguishes this music from the rest of its broader parent genre. level "genre": a broader genre.
3. At most 6 labels, most specific first. Use the common English name of the genre or scene.
4. If no passage supports any genre label, return {"labels": []}.
5. Cite evidence only by the ids [E1], [E2], ... given. Context lines are not citable."""


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=120)

    @staticmethod
    def key(url, params, body=None):
        return json.dumps([url, params, body], sort_keys=True, ensure_ascii=False)

    def get(self, k):
        row = self.db.execute("select status, body from r where k=?", (k,)).fetchone()
        return row

    def put(self, k, status, body):
        self.db.execute("insert or replace into r values (?,?,?,?)",
                        (k, status, body, dt.datetime.now(dt.timezone.utc).isoformat()))
        self.db.commit()


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k and os.environ.get("LIVE_CALLS"):
        raise SystemExit("set OPENROUTER_API_KEY")
    return k  # empty offline: only cached answers are used


def llm_call(key, model, system, user, run, temperature=0.0, max_tokens=4000):
    """Returns (status, body_text). Not cached here; the caller caches."""
    payload = dict(model=model, temperature=temperature, max_tokens=max_tokens, seed=run,
                   response_format={"type": "json_object"},
                   messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    req = urllib.request.Request(OPENROUTER, data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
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
    """The LAST complete top-level JSON object in the text."""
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


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())


def page_text(html):
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title else ""
    for t in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg"]):
        t.decompose()
    return title, " ".join(soup.get_text(" ").split())


def passages(text, names, width=700, max_n=3):
    spans = []
    low = text.casefold()
    for n in names:
        n = n.casefold().strip()
        if len(n) < 3:
            continue
        for m in re.finditer(re.escape(n), low):
            spans.append((max(0, m.start() - width), min(len(text), m.end() + width)))
    if not spans:
        return []
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [text[a:b] for a, b in merged[:max_n]]


def build_evidence(cache):
    ev = pd.read_csv(ROOT / "data" / "interim" / "goldA_evidence.csv")
    man = pd.read_csv(ROOT / "data" / "raw" / "goldA_manual_evidence.csv")
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    pages = {}
    bundles = {}
    for _, a in A.iterrows():
        row = ev[(ev.case == a.case) & (ev.artist == a["name"])]
        names = [a["name"]]
        if len(row) and pd.notna(row.variants.iloc[0]):
            names += [v for v in str(row.variants.iloc[0]).split(" | ") if v]
        keys = str(row.evidence.iloc[0]).split(" || ") if len(row) and pd.notna(row.evidence.iloc[0]) else []
        urls = []
        for k in keys:
            urls += [u.rstrip(".,;)") for u in URL_RE.findall(k)]
        urls += man[(man.case == a.case) & (man.artist == a["name"])].url.tolist()
        wiki = {}
        for k in keys:
            m = WIKI_RE.match(k)
            if m and "http" not in k:
                lang, title = m.group(1), m.group(2).strip()
                u = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
                urls.append(u)
                wiki[u] = (lang, title)
        urls = list(dict.fromkeys(urls))
        items, context = [], [URL_RE.sub("", k).strip(" :") for k in keys if not WIKI_RE.match(k)]
        for u in urls:
            if u not in pages:
                if u in wiki:
                    lang, title = wiki[u]
                    got = cache.get(Cache.key(f"https://{lang}.wikipedia.org/w/api.php", {
                        "action": "query", "explaintext": 1, "format": "json", "prop": "extracts",
                        "redirects": 1, "titles": title}))
                    pg = next(iter(json.loads(got[1]).get("query", {}).get("pages", {}).values()), {}) if got and got[0] == 200 else {}
                    pages[u] = (f"Wikipedia ({lang}): {pg.get('title', title)}", " ".join(pg["extract"].split())) if pg.get("extract") else None
                else:
                    got = cache.get(Cache.key(u, {"_purpose": "evidence_page"}))
                    pages[u] = page_text(got[1]) if got and got[0] == 200 else None
            if pages[u] is None:
                continue
            title, text = pages[u]
            ps = passages(text, names)
            if not ps:
                ps = ["[artist name not found on this page] " + text[:800]]
            items.append(dict(id=f"E{len(items) + 1}", url=u, title=title, passages=ps))
        bundles[a.artist_id] = dict(name=a["name"], names=list(dict.fromkeys(names)), items=items, context=context)
    return bundles


def user_message(b):
    lines = [f"Artist: {b['name']}"]
    if len(b["names"]) > 1:
        lines.append("Also written as: " + ", ".join(b["names"][1:]))
    lines.append("\nEvidence passages (citable):")
    if not b["items"]:
        lines.append("(none)")
    for it in b["items"]:
        lines.append(f"[{it['id']}] {it['title']} <{it['url']}>")
        for p in it["passages"]:
            lines.append("  ... " + p + " ...")
    if b["context"]:
        lines.append("\nContext (not citable): " + "; ".join(b["context"]))
    return "\n".join(lines)


def run_panel(cache, bundles, key):
    jobs = []
    for aid, b in bundles.items():
        msg = user_message(b)
        for model in PANEL:
            for run in range(1, RUNS + 1):
                jobs.append((aid, model, run, msg))
    results = {}
    todo = []
    for aid, model, run, msg in jobs:
        k = Cache.key(OPENROUTER, {"model": model, "run": run, "temperature": 0, "system": SYSTEM}, msg)
        got = cache.get(k)
        if got and got[0] == 200 and (answered(got[1]) or at_limit(got[1])):
            results[(aid, model, run)] = got[1]
        else:
            todo.append((aid, model, run, msg, k))
    print(f"panel calls: {len(jobs)} total, {len(todo)} live", flush=True)
    if todo and not os.environ.get("LIVE_CALLS"):
        print(f"offline: {len(todo)} uncached LLM calls skipped (set LIVE_CALLS=1 to make them)", flush=True)
        todo = []
    with cf.ThreadPoolExecutor(24) as ex:
        futs = {ex.submit(llm_call, key, m, SYSTEM, msg, run): (aid, m, run, k) for aid, m, run, msg, k in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            aid, m, run, k = futs[f]
            status, body = f.result()
            cache.put(k, status, body)
            if status == 200:
                results[(aid, m, run)] = body
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    return results


def at_limit(body):
    """Response that used (almost) the whole 4000-token budget: accepted as final, never re-requested."""
    try:
        return int((json.loads(body).get("usage") or {}).get("completion_tokens") or 0) >= 3900
    except Exception:
        return False


def answered(body):
    try:
        ch = json.loads(body)["choices"][0]
    except Exception:
        return False
    return bool(ch["message"].get("content")) and ch.get("finish_reason") != "length"


def wikidata_qid(cache, label):
    """Search Wikidata (en) and keep the first hit that is a music genre (P31/P279 in GENRE_CLASSES, one hop)."""
    def get(params):
        k = Cache.key(WIKIDATA, params)
        got = cache.get(k)
        if got and got[0] == 200:
            return json.loads(got[1])
        req = urllib.request.Request(WIKIDATA + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "genre-sparsity-research/1.0 (genre mapping)"})
        with polite_open(req) as r:
            body = r.read().decode()
        cache.put(k, 200, body)
        time.sleep(0.5)
        return json.loads(body)

    hits = get({"action": "wbsearchentities", "format": "json", "language": "en", "type": "item",
                "limit": 7, "search": label}).get("search", [])
    if not hits:
        return None, None
    ids = "|".join(h["id"] for h in hits)
    ents = get({"action": "wbgetentities", "format": "json", "ids": ids, "props": "claims|labels",
                "languages": "en"}).get("entities", {})
    for h in hits:
        cl = ents.get(h["id"], {}).get("claims", {})
        cls = {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for p in ("P31", "P279") for c in cl.get(p, [])}
        if cls & GENRE_CLASSES or "Q188451" in cls:
            return h["id"], h.get("label")
    return None, None


def fleiss(matrix):
    """matrix: items x raters, binary 0/1."""
    m = np.asarray(matrix, float)
    n_items, n_r = m.shape
    p1 = m.sum() / (n_items * n_r)
    pe = p1 ** 2 + (1 - p1) ** 2
    yes = m.sum(1)
    pi = (yes * (yes - 1) + (n_r - yes) * (n_r - yes - 1)) / (n_r * (n_r - 1))
    po = pi.mean()
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Cache(CACHE)
    bundles = build_evidence(cache)
    print("artists with >=1 citable evidence page:", sum(bool(b["items"]) for b in bundles.values()), "/", len(bundles))
    raw = run_panel(cache, bundles, api_key())

    recs = []
    with open(OUT / "raw_outputs.jsonl", "w", encoding="utf-8") as fh:
        for (aid, model, run), body in sorted(raw.items()):
            d = json.loads(body)
            content = d["choices"][0]["message"].get("content") or ""
            parsed = parse_json(content)
            fh.write(json.dumps(dict(artist_id=aid, model=model, run=run, content=content, parsed=parsed,
                                     usage=d.get("usage"), model_returned=d.get("model")), ensure_ascii=False) + "\n")
            ids = {it["id"]: it["url"] for it in bundles[aid]["items"]}
            for lab in (parsed or {}).get("labels", []) if isinstance(parsed, dict) else []:
                if not isinstance(lab, dict) or not str(lab.get("label", "")).strip():
                    continue
                cited = [ids[e.strip("[] ")] for e in lab.get("evidence", []) if e.strip("[] ") in ids]
                recs.append(dict(artist_id=aid, model=model, run=run, label=str(lab["label"]).strip(),
                                 level=lab.get("level"), urls=cited))
    R = pd.DataFrame(recs)
    print("parsed label rows:", len(R), "| failed/empty responses:",
          len(bundles) * len(PANEL) * RUNS - len(raw))

    lmap = {}
    for lab in sorted(R.label.unique()):
        qid, qlabel = wikidata_qid(cache, lab)
        lmap[lab] = dict(label=lab, norm=norm(lab), qid=qid, wikidata_label=qlabel)
    LM = pd.DataFrame(lmap.values())
    LM.to_csv(OUT / "label_map.csv", index=False)
    R["unit"] = R.label.map(lambda l: lmap[l]["qid"] or "str:" + lmap[l]["norm"])

    per_run = R.groupby(["artist_id", "model", "run"]).unit.apply(set)
    stab = []
    for model in PANEL:
        js = []
        for aid in bundles:
            sets = [per_run.get((aid, model, r), set()) for r in range(1, RUNS + 1)]
            for s1, s2 in itertools.combinations(sets, 2):
                js.append(1.0 if not (s1 | s2) else len(s1 & s2) / len(s1 | s2))
        stab.append(dict(model=model, mean_pairwise_jaccard=np.mean(js), n_pairs=len(js)))
    pd.DataFrame(stab).to_csv(OUT / "stability.csv", index=False)

    cnt = R.drop_duplicates(["artist_id", "model", "run", "unit"]).groupby(["artist_id", "model", "unit"]).run.nunique()
    model_sets = cnt[cnt >= 2].reset_index()[["artist_id", "model", "unit"]]

    gold, dis, items = [], [], []
    for aid in bundles:
        ms = model_sets[model_sets.artist_id == aid]
        units = set(R[R.artist_id == aid].unit)
        for u in sorted(units):
            who = sorted(ms[ms.unit == u].model)
            items.append([int(m in who) for m in PANEL])
            sub = R[(R.artist_id == aid) & (R.unit == u) & R.model.isin(who)]
            urls = sorted({x for us in sub.urls for x in us})
            scene_votes = sub.groupby("model")["level"].agg(lambda s: (s == "scene").mean() >= 0.5).sum()
            label = sub.label.mode().iloc[0] if len(sub) else R[(R.artist_id == aid) & (R.unit == u)].label.iloc[0]
            if len(who) >= 2 and urls:
                gold.append(dict(artist_id=aid, label=label, ontology_id=u if not u.startswith("str:") else "",
                                 level="scene" if scene_votes >= 2 else "genre", annotator="|".join(who),
                                 round=1, evidence_urls=" ".join(urls), n_models=len(who)))
            else:
                reason = "single model" if len(who) <= 1 else "no fetched evidence URL cited"
                dis.append(dict(artist_id=aid, label=label, unit=u, models=",".join(who) or "(none at majority)",
                                outcome="rejected", reason=reason))
    G = pd.DataFrame(gold)
    G.to_csv(ROOT / "data" / "gold_b.csv", index=False, encoding="utf-8")
    pd.DataFrame(dis).to_csv(OUT / "disagreements.csv", index=False, encoding="utf-8")

    A = pd.read_csv(ROOT / "data" / "artists.csv")
    st = A[["artist_id", "case", "gold_a"]].copy()
    st["n_gold_labels"] = st.artist_id.map(G.groupby("artist_id").size()).fillna(0).astype(int)
    st["has_scene_label"] = st.artist_id.isin(G[G.level == "scene"].artist_id)
    st["has_evidence_page"] = st.artist_id.map(lambda a: bool(bundles[a]["items"]))
    st["status"] = np.where(st.n_gold_labels > 0, "labelled", "uncertain")
    st.to_csv(OUT / "status.csv", index=False)

    M = np.array(items)
    agr = [dict(measure="fleiss_kappa", raters="|".join(PANEL), items=len(M), value=fleiss(M))]
    for (i, a), (j, b) in itertools.combinations(enumerate(PANEL), 2):
        agr.append(dict(measure="cohen_kappa", raters=f"{a}|{b}", items=len(M), value=cohen(M[:, i], M[:, j])))
    scene_sets = R[R.level == "scene"].drop_duplicates(["artist_id", "model", "run"]).groupby(["artist_id", "model"]).run.nunique()
    S = np.array([[int(scene_sets.get((aid, m), 0) >= 2) for m in PANEL] for aid in bundles])
    agr.append(dict(measure="fleiss_kappa_has_scene_label", raters="|".join(PANEL), items=len(S), value=fleiss(S)))
    pd.DataFrame(agr).assign(run_date=time.strftime("%Y-%m-%d")).to_csv(OUT / "agreement.csv", index=False)

    print(pd.DataFrame(agr)[["measure", "value"]].to_string(index=False))
    print(st[st.gold_a].groupby("case").agg(n=("artist_id", "size"), uncertain=("status", lambda s: (s == "uncertain").sum()),
                                           with_scene=("has_scene_label", "sum")).to_string())
    usage = defaultdict(float)
    for (aid, model, run), body in raw.items():
        u = json.loads(body).get("usage") or {}
        usage[model] += float(u.get("cost") or 0)
    print("cost by model (USD):", {k: round(v, 3) for k, v in usage.items()})


if __name__ == "__main__":
    main()
