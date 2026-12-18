"""E4(c): artist name + retrieved documentary evidence. Self-contained apart from src/experiments/e4.py helpers."""
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "experiments"))
import e4  # noqa: E402

OUT = ROOT / "results" / "E4c"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
RETRIEVER = "deepseek/deepseek-v4.1-flash"
WEB = {"id": "web", "engine": "exa", "max_results": 8}
N_PASSAGES, WIDTH, REPS = 6, 700, 3
MAX_TOKENS = {"mistralai/mistral-large-4-0": 6000}
BUDGET = float(os.environ.get("E4C_BUDGET_USD", "15"))
URL_RE = re.compile(r"https?://[^\s|]+")

SYSTEM = """You are a music expert. For the music artist given, say which genres and which specific music scene the artist belongs to.
You are given passages retrieved from the web. Use them as evidence; they may be irrelevant or about a different person with the same name.
If neither the passages nor your knowledge identify this specific artist, set "known" to false and do not guess.
Reply with JSON only, exactly this shape:
{"genres": ["<up to 5 genre names, most specific first>"], "scene": "<the most specific named scene, movement or microgenre the artist is part of, or null>", "known": true or false, "supporting_passage": "<a short verbatim quote from one passage that supports the scene or genres, or null>", "source_url": "<the URL of that passage, or null>"}"""


def post(payload, key, timeout=120):
    req = urllib.request.Request(OPENROUTER, data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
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


def cost_of(body):
    try:
        return float((json.loads(body).get("usage") or {}).get("cost") or 0)
    except Exception:
        return 0.0


def run_jobs(cache, jobs, key, budget, workers=12):
    """jobs: (job_id, cache_key, payload). Returns {job_id: body}; stops at `budget` USD of NEW spend."""
    res, todo, spent = {}, [], 0.0
    for jid, k, payload in jobs:
        row = cache.get(k)
        if row and row[0] == 200:
            res[jid] = row[1]
        else:
            todo.append((jid, k, payload))
    print(f"calls: {len(jobs)} total, {len(todo)} live", flush=True)
    if todo and not os.environ.get("LIVE_CALLS"):
        print(f"offline: {len(todo)} uncached LLM calls skipped (set LIVE_CALLS=1 to make them)", flush=True)
        todo = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(post, p, key): (jid, k) for jid, k, p in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            jid, k = futs[f]
            status, body = f.result()
            cache.put(k, status, body)
            if status == 200:
                res[jid] = body
                spent += cost_of(body)
            if spent > budget:
                for g in futs:
                    g.cancel()
                raise SystemExit(f"STOPPED: new spend ${spent:.2f} > budget ${budget}")
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} spent ${spent:.2f}", flush=True)
    print(f"new spend: ${spent:.2f}", flush=True)
    return res, spent


def artists():
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    A = A[A.gold_a][["artist_id", "name", "case"]]
    dev = pd.DataFrame(dict(artist_id=[f"DEV-{i:02d}" for i in range(len(e4.DEV_ARTISTS))], name=e4.DEV_ARTISTS, case="dev"))
    return pd.concat([A, dev], ignore_index=True)


def queries(name):
    return [f'"{name}" music artist', f'"{name}" DJ producer label']


def retrieve(cache, key, budget):
    A = artists()
    jobs = []
    for _, a in A.iterrows():
        for qi, q in enumerate(queries(a["name"])):
            payload = dict(model=RETRIEVER, max_tokens=16, temperature=0, plugins=[WEB],
                           messages=[{"role": "user", "content": q}])
            k = e4.Cache.key(OPENROUTER, {"purpose": "e4c_retrieve", "model": RETRIEVER, "web": WEB}, q)
            jobs.append((f"{a.artist_id}|{qi}", k, payload))
    res, spent = run_jobs(cache, jobs, key, budget, workers=8)
    rows = []
    for jid, body in res.items():
        aid, qi = jid.split("|")
        msg = json.loads(body)["choices"][0]["message"]
        for rank, an in enumerate(msg.get("annotations") or []):
            c = an.get("url_citation") or {}
            if c.get("url"):
                rows.append(dict(artist_id=aid, query=int(qi), rank=rank, url=c["url"], title=c.get("title"),
                                 content=c.get("content") or ""))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "retrieved.csv", index=False, encoding="utf-8")
    print("retrieved results:", len(R), "| artists with >= 1 result:", R.artist_id.nunique(), "/", len(A))
    return spent


def canon(u):
    p = urlparse(u.strip())
    return (p.netloc.lower().removeprefix("www.").removeprefix("m.") + p.path.rstrip("/")).lower()


def shingles(t, n=5):
    w = re.findall(r"\w+", t.casefold())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def evidence():
    sys.path.insert(0, str(ROOT / "src" / "experiments"))
    import gold_b
    R = pd.read_csv(OUT / "retrieved.csv").fillna("")
    A = artists().set_index("artist_id")
    cache = gold_b.Cache(gold_b.CACHE)
    bundles = gold_b.build_evidence(cache)
    rows, ov = [], []
    for aid, g in R.sort_values(["query", "rank"]).groupby("artist_id", sort=False):
        name = A.loc[aid, "name"]
        gb = bundles.get(aid, {"items": [], "names": [name]})
        gold_urls = {canon(it["url"]) for it in gb["items"]}
        gold_dom = {urlparse(it["url"]).netloc.lower().removeprefix("www.") for it in gb["items"]}
        gold_sh = set().union(*[shingles(" ".join(it["passages"])) for it in gb["items"]]) if gb["items"] else set()
        seen, kept = set(), 0
        for _, r in g.iterrows():
            cu = canon(r.url)
            if cu in seen:
                continue
            seen.add(cu)
            dom = urlparse(r.url).netloc.lower().removeprefix("www.")
            if cu in gold_urls:
                ov.append(dict(artist_id=aid, url=r.url, decision="dropped: exact gold-A evidence URL"))
                continue
            ps = gold_b.passages(r.content, gb.get("names") or [name], width=WIDTH, max_n=1)
            text = ps[0] if ps else r.content[:2 * WIDTH]
            if not text.strip() or kept >= N_PASSAGES:
                continue
            sh = shingles(text)
            overlap = len(sh & gold_sh) / len(sh) if sh else 0.0
            flag = "same domain as gold evidence" if dom in gold_dom else ("text overlap >= 0.5" if overlap >= 0.5 else "")
            if flag:
                ov.append(dict(artist_id=aid, url=r.url, decision=f"kept, flagged: {flag}", shingle_overlap=overlap))
            rows.append(dict(artist_id=aid, pid=f"P{kept + 1}", url=r.url, title=r.title, text=text,
                             name_found=bool(ps), flagged=bool(flag), shingle_overlap=overlap))
            kept += 1
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "evidence.csv", index=False, encoding="utf-8")
    pd.DataFrame(ov).to_csv(OUT / "overlap.csv", index=False, encoding="utf-8")
    A2 = A.reset_index()
    s = A2.assign(n_passages=A2.artist_id.map(E.groupby("artist_id").size()).fillna(0),
                  n_flagged=A2.artist_id.map(E.groupby("artist_id").flagged.sum()).fillna(0),
                  name_found=A2.artist_id.map(E.groupby("artist_id").name_found.sum()).fillna(0))
    s.to_csv(OUT / "evidence_coverage.csv", index=False)
    print(s.groupby("case")[["n_passages", "n_flagged", "name_found"]].agg(["mean", lambda x: (x > 0).mean()]).round(2).to_string())


def user_msg(name, E):
    ev = E[E.artist_id_name == name] if "artist_id_name" in E else E
    lines = [f"Artist: {name}", "", "Retrieved passages:"]
    if not len(ev):
        lines.append("(none)")
    for _, p in ev.iterrows():
        lines.append(f"[{p.pid}] {p.title} <{p.url}>\n  ... {p.text} ...")
    return "\n".join(lines)


def llm_jobs(ids, reps, A, E):
    jobs = []
    for aid in ids:
        msg = user_msg(A.loc[aid, "name"], E[E.artist_id == aid])
        for m in e4.MODELS:
            for rep in range(1, reps + 1):
                payload = dict(model=m, temperature=0, seed=rep, max_tokens=MAX_TOKENS.get(m, e4.MAX_TOKENS), response_format={"type": "json_object"},
                               messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
                               **e4.MODEL_PARAMS.get(m, {}))
                k = e4.Cache.key(OPENROUTER, {"purpose": "e4c", "model": m, "seed": rep, "system": SYSTEM,
                                              "max_tokens": MAX_TOKENS.get(m, e4.MAX_TOKENS), **e4.MODEL_PARAMS.get(m, {})}, msg)
                jobs.append((f"{aid}|{m}|{rep}", k, payload))
    return jobs


def run_llm(cache, key, budget, dev):
    A = artists().set_index("artist_id")
    E = pd.read_csv(OUT / "evidence.csv").fillna("")
    ids = [a for a in A.index if a.startswith("DEV")] if dev else [a for a in A.index if not a.startswith("DEV")]
    if not dev:
        random.Random(0).shuffle(ids)
    res, spent = run_jobs(cache, llm_jobs(ids, 1 if dev else REPS, A, E), key, budget)
    name = "dev_outputs.jsonl" if dev else "raw_outputs.jsonl"
    ok = {}
    with open(OUT / name, "w", encoding="utf-8") as fh:
        for jid, body in sorted(res.items()):
            aid, m, rep = jid.split("|")
            d = json.loads(body)
            content = d["choices"][0]["message"].get("content")
            p = e4.parse_json(content)
            valid = isinstance(p, dict) and {"genres", "scene", "known"} <= set(p)
            ok.setdefault(m, []).append(valid)
            fh.write(json.dumps(dict(artist_id=aid, model=m, rep=int(rep), parsed=p, valid=valid, content=content,
                                     usage=d.get("usage"), date=time.strftime("%Y-%m-%d")), ensure_ascii=False) + "\n")
    print({m: f"{sum(v)}/{len(v)} valid" for m, v in ok.items()})
    return spent


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    cache, key = e4.Cache(), e4.api_key()
    if stage == "retrieve":
        retrieve(cache, key, min(BUDGET, 5.0))
    elif stage == "evidence":
        evidence()
    elif stage in ("dev", "run"):
        run_llm(cache, key, BUDGET, stage == "dev")
    elif stage == "score":
        score()


def score():
    import collections
    KS = (1, 3, 5)
    cache = e4.Cache()
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id")
    E = pd.read_csv(OUT / "evidence.csv").fillna("")
    broad = {e4.norm(b) for b in e4.BROAD}
    qids = sorted(GB.ontology_id.dropna().unique())
    names_of = {}
    for i in range(0, len(qids), 40):
        ents = (cache.get_json(e4.WIKIDATA, {"action": "wbgetentities", "format": "json", "ids": "|".join(qids[i:i + 40]),
                                             "props": "labels|aliases"}) or {}).get("entities", {})
        for q, e in ents.items():
            names_of[q] = {e4.norm(v["value"]) for v in e.get("labels", {}).values()} | \
                          {e4.norm(a["value"]) for al in e.get("aliases", {}).values() for a in al}
    gold = {aid: [dict(names=({e4.norm(r.label)} | names_of.get(r.ontology_id, set())) - {""}, relevant=e4.norm(r.label) not in broad)
                  for _, r in g.iterrows()] for aid, g in GB.groupby("artist_id")}

    def clean(y):
        return e4.norm(re.sub(r"\([^)]*\)", " ", y))

    def labels_of(p):
        out = []
        if isinstance(p, dict):
            for x in ([p.get("scene")] if isinstance(p.get("scene"), str) else []) + [g for g in (p.get("genres") or []) if isinstance(g, str)]:
                if clean(x) and clean(x) not in [clean(y) for y in out]:
                    out.append(x)
        return out

    rows = []
    for mode, path in (("a", ROOT / "results" / "E4" / "raw_outputs.jsonl"), ("b", ROOT / "results" / "E4" / "raw_outputs.jsonl"),
                       ("c", OUT / "raw_outputs.jsonl")):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if mode in ("a", "b") and d["mode"] != mode:
                continue
            p = d["parsed"] if isinstance(d["parsed"], dict) else None
            rows.append(dict(artist_id=d["artist_id"], model=d["model"], mode=mode, rep=d["rep"], parsed=p is not None,
                             known=bool(p and p.get("known") is True), labels=labels_of(p),
                             quote=p.get("supporting_passage") if (mode == "c" and p) else None,
                             url=p.get("source_url") if (mode == "c" and p) else None))
    R = pd.DataFrame(rows)
    ok = R[R.parsed].groupby(["artist_id", "model", "mode"]).rep.nunique()
    full = ok[ok >= 2].reset_index().groupby("artist_id").size()
    need = R.model.nunique() * 3
    same = sorted(a for a, n in full.items() if n == need and ST.status.get(a) == "labelled" and ST.gold_a.get(a))
    flagged = set(E[E.flagged.astype(str) == "True"].artist_id)
    print("common artists (all models, modes a/b/c):", len(same), "| with a flagged passage:", len(set(same) & flagged))

    def match(pred, g):
        n = clean(pred)
        if n in g["names"]:
            return True
        return g["relevant"] and any(len(x) >= 4 and re.search(rf"(?<!\w){re.escape(x)}(?!\w)", n) for x in g["names"])

    per = []
    for (aid, m, mode), g in R[R.artist_id.isin(same)].groupby(["artist_id", "model", "mode"]):
        g = g[g.parsed]
        abstain = (~g.known).sum() >= 2
        c = collections.Counter(x for labs in g.labels for x in dict.fromkeys(clean(y) for y in labs))
        first = {}
        for labs in g.sort_values("rep").labels:
            for y in labs:
                first.setdefault(clean(y), y)
        order = [first[n] for n in first if c[n] >= 2]
        gl, rel = gold[aid], [x for x in gold[aid] if x["relevant"]]
        for K in KS:
            pred = [] if abstain else order[:K]
            per.append(dict(artist_id=aid, case=ST.case[aid], model=m.split("/")[1], mode=mode, K=K, answered=len(pred) > 0,
                            precision=np.mean([any(match(p, x) for x in gl) for p in pred]) if pred else np.nan,
                            recall=np.mean([any(match(p, x) for p in pred) for x in gl]),
                            any_k_relevant=bool(rel) and any(any(match(p, x) for p in pred) for x in rel),
                            flagged_evidence=aid in flagged))
    P = pd.DataFrame(per)
    P.to_csv(OUT / "consistent_per_artist.csv", index=False)
    rng = np.random.default_rng(0)
    agg = []
    for subset, PP in (("all common artists", P), ("no flagged evidence", P[~P.flagged_evidence])):
        for (m, mode, K), d in PP.groupby(["model", "mode", "K"]):
            for case in sorted(d.case.unique()) + ["ALL"]:
                x = d if case == "ALL" else d[d.case == case]
                a = x[x.answered]
                prec, rec_a = a.precision.mean(), a.recall.mean()
                row = dict(subset=subset, model=m, mode=mode, K=K, case=case, n=len(x), coverage=x.answered.mean(),
                           precision=prec, recall_all=x.recall.where(x.answered, 0).mean(), recall_answered=rec_a,
                           f1_answered=2 * prec * rec_a / (prec + rec_a) if prec + rec_a else 0.0, any_k_relevant=x.any_k_relevant.mean())
                if case == "ALL":
                    fns = (("precision", lambda s: s[s.answered].precision.mean()), ("recall_all", lambda s: s.recall.where(s.answered, 0).mean()),
                           ("coverage", lambda s: s.answered.mean()), ("any_k_relevant", lambda s: s.any_k_relevant.mean()))
                    for k, fn in fns:
                        bs = [fn(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(1000)]
                        row[f"{k}_ci"] = f"[{np.nanpercentile(bs, 2.5):.3f}, {np.nanpercentile(bs, 97.5):.3f}]"
                agg.append(row)
    AG = pd.DataFrame(agg)
    AG.to_csv(OUT / "consistent_metrics_abc.csv", index=False)

    C = R[(R["mode"] == "c") & R.parsed & R.known].copy()
    ev = {aid: g for aid, g in E.groupby("artist_id")}
    strip = lambda t: " ".join(re.sub(r"[“”\"'‘’\[\]0-9]", "", str(t)).split()).casefold()

    def valid_cite(r):
        g = ev.get(r.artist_id)
        if g is None or not isinstance(r.quote, str) or not r.quote.strip():
            return pd.Series(dict(has_quote=False, quote_in_passage=False, url_supplied=False, quote_in_cited_url=False))
        q = strip(r.quote)[:200]
        texts = {u: strip(t) for u, t in zip(g.url, g.text)}
        return pd.Series(dict(has_quote=True, quote_in_passage=any(q and q in t for t in texts.values()),
                              url_supplied=r.url in texts, quote_in_cited_url=bool(r.url in texts and q in texts[r.url])))
    C = pd.concat([C, C.apply(valid_cite, axis=1)], axis=1)
    C["case"] = C.artist_id.map(lambda a: ST.case.get(a, "dev"))
    C["model_s"] = C.model.str.split("/").str[1]
    CV = C.groupby(["model_s", "case"])[["has_quote", "quote_in_passage", "url_supplied", "quote_in_cited_url"]].mean()
    CV["n_known_answers"] = C.groupby(["model_s", "case"]).size()
    CV.reset_index().to_csv(OUT / "citation_validity.csv", index=False)
    print(AG[(AG.case == "ALL") & (AG.K == 3) & (AG.subset == "all common artists")][
        ["model", "mode", "n", "coverage", "precision", "recall_all", "any_k_relevant"]].round(3).to_string(index=False))
    print(C.groupby("model_s")[["has_quote", "quote_in_passage", "url_supplied", "quote_in_cited_url"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
