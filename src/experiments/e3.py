"""E3: cross-lingual label mapping with Muzeeglot (Epure et al. 2020). Self-contained."""
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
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
OUT = ROOT / "results" / "E3"
CACHE = ROOT / "data" / "interim" / "cache.sqlite"
WIKIDATA = "https://www.wikidata.org/w/api.php"
KS = (1, 5, 10)
CASES = ["Amapiano (control)", "Neoperreo", "Kyiv techno/rave (Ukrainian artists only)", "Asian Underground", "Mahraganat"]
BROAD = ["electronic", "electronic dance music", "electronica", "dance", "dance pop", "house", "deep house",
         "tech house", "techno", "minimal techno", "acid techno", "industrial techno", "hard techno", "trance",
         "ambient", "experimental", "idm", "breakbeat", "drum and bass", "dubstep", "bass", "dub", "trip hop",
         "downtempo", "hip hop", "rap", "trap", "latin trap", "pop", "world", "african", "arabic", "arabic pop",
         "latin", "latin pop", "reggaeton", "urban", "r&b", "contemporary r&b", "soul", "funk", "jazz", "rock",
         "indie", "alternative", "folk", "club", "afrobeats", "afro house", "kwaito", "shaabi", "chaabi",
         "bhangra", "asian", "indian", "bollywood"]


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())


def wikidata_labels(db, qids, langs):
    """Labels (lang -> set of strings, union over every cached copy, so the result does not depend on cache order)"""
    out = {}
    for (body,) in db.execute("select body from r where k like '%wikidata.org%wbgetentities%' and status=200"):
        for q, e in json.loads(body).get("entities", {}).items():
            if q in qids and "labels" in e:
                for l, v in e["labels"].items():
                    out.setdefault(q, {}).setdefault(l, set()).add(v["value"])
    missing = [q for q in qids if q not in out or not set(langs) & set(out[q])]
    for i in range(0, len(missing), 40):
        params = {"action": "wbgetentities", "format": "json", "ids": "|".join(missing[i:i + 40]), "props": "labels"}
        k = json.dumps([WIKIDATA, params, None], sort_keys=True, ensure_ascii=False)
        req = urllib.request.Request(WIKIDATA + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "genre-sparsity-research/1.0 (genre mapping)"})
        body = polite_open(req).read().decode()
        import datetime as dt
        db.execute("insert or replace into r values (?,?,?,?)", (k, 200, body, dt.datetime.now(dt.timezone.utc).isoformat()))
        db.commit()
        for q, e in json.loads(body).get("entities", {}).items():
            for l, v in e.get("labels", {}).items():
                out.setdefault(q, {}).setdefault(l, set()).add(v["value"])
    return out


class Space:
    def __init__(self):
        E = pd.read_csv(ROOT / "data" / "muzeeglot" / "embeddings.csv", header=None)
        self.keys = E[0].tolist()
        self.lang = np.array([k.split(":", 1)[0] for k in self.keys])
        self.name = [k.split(":", 1)[1] for k in self.keys]
        V = E.iloc[:, 1:].to_numpy(float)
        self.V = V / np.linalg.norm(V, axis=1, keepdims=True)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.langs = sorted(pd.read_csv(ROOT / "data" / "muzeeglot" / "languages.csv", header=None)[0])

    def lookup(self, lang, label):
        s = unicodedata.normalize("NFKC", str(label)).casefold().strip()
        for cand in (s, s + " music", re.sub(r"\s+music$", "", s)):
            if f"{lang}:{cand}" in self.index:
                return f"{lang}:{cand}"
        return None

    def topk(self, key, tgt, k):
        i = self.index[key]
        mask = self.lang == tgt
        sims = self.V[mask] @ self.V[i]
        idx = np.where(mask)[0][np.argsort(-sims)[:k]]
        return [self.keys[j] for j in idx]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = Space()
    db = sqlite3.connect(CACHE, timeout=120)
    L = pd.read_csv(ROOT / "results" / "E2" / "labels.csv")
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv")
    st = dict(run_date=time.strftime("%Y-%m-%d"),
              input_hash=hashlib.sha256((ROOT / "results" / "E2" / "labels.csv").read_bytes()
                                        + (ROOT / "data" / "gold_b.csv").read_bytes()).hexdigest()[:12],
              muzeeglot=(ROOT / "data" / "muzeeglot" / "SOURCE.txt").read_text().split()[2])

    corpus_langs = L[L.gold_a].groupby("language").artist_id.nunique().rename("artists_with_label_in_language")
    pd.DataFrame({"in_muzeeglot": [l in sp.langs for l in corpus_langs.index]}, index=corpus_langs.index) \
        .join(corpus_langs).sort_values("artists_with_label_in_language", ascending=False) \
        .assign(**st).to_csv(OUT / "languages.csv")

    wd_all = {}
    for (body,) in db.execute("select body from r where k like '%wikidata.org%wbgetentities%' and status=200"):
        for q, e in json.loads(body).get("entities", {}).items():
            if "labels" in e:
                wd_all.setdefault(q, {}).update({l: v["value"] for l, v in e["labels"].items()})
    pairs = []
    for q, labs in wd_all.items():
        inv = {l: sp.lookup(l, labs[l]) for l in sp.langs if l in labs}
        inv = {l: k for l, k in inv.items() if k}
        for s_l, s_k in inv.items():
            for t_l, t_k in inv.items():
                if s_l != t_l:
                    top = sp.topk(s_k, t_l, 10)
                    pairs.append(dict(qid=q, src=s_k, tgt=t_k, identical_string=s_k.split(":", 1)[1] == t_k.split(":", 1)[1],
                                      **{f"top{k}": t_k in top[:k] for k in KS}))
    P = pd.DataFrame(pairs)
    val = P.groupby("identical_string")[[f"top{k}" for k in KS]].mean().assign(n_pairs=P.groupby("identical_string").size())
    val.loc["all"] = list(P[[f"top{k}" for k in KS]].mean()) + [len(P)]
    val.assign(**st).to_csv(OUT / "validity.csv")
    print("validity (translation retrieval):\n", val.round(3).to_string())

    def try_lang(r):
        if r.language in sp.langs:
            return r.language
        if r.language == "und":
            return "en"
        return None
    L["tried_lang"] = L.apply(try_lang, axis=1)
    L["vocab_key"] = [sp.lookup(l, lab) if l else None for l, lab in zip(L.tried_lang, L.label)]
    L["in_vocab"] = L.vocab_key.notna()
    L[["artist_id", "case", "gold_a", "source", "language", "label", "tried_lang", "vocab_key", "in_vocab"]] \
        .to_csv(OUT / "oov_labels.csv", index=False, encoding="utf-8")
    g = L[L.gold_a]
    o1 = g.groupby(["source", "language"]).agg(n_labels=("label", "size"), n_in_vocab=("in_vocab", "sum"))
    o1["oov_rate"] = 1 - o1.n_in_vocab / o1.n_labels
    o1 = o1.reset_index().assign(level="source_language")
    o2 = g.groupby(["case", "artist_id"]).in_vocab.any().groupby("case").agg(
        n_artists_with_labels="size", n_all_oov=lambda s: (~s).sum()).reset_index()
    o2["share_all_oov"] = o2.n_all_oov / o2.n_artists_with_labels
    o2 = o2.assign(level="case_artists")
    pd.concat([o1, o2]).assign(**st).to_csv(OUT / "oov.csv", index=False)
    print("\nOOV by source:", g.groupby("source").in_vocab.mean().map(lambda x: round(1 - x, 3)).to_dict())

    gold_q = sorted(GB.ontology_id.dropna().unique())
    wdl = wikidata_labels(db, gold_q, sp.langs)
    broad_n = {norm(b) for b in BROAD}
    nb_rows, art = [], []
    labelled = set(ST[ST.status == "labelled"].artist_id)
    for _, s in ST[ST.gold_a].iterrows():
        aid = s.artist_id
        a = g[(g.artist_id == aid) & g.in_vocab]
        gb = GB[GB.artist_id == aid]
        targets = {"any": {}, "relevant": {}}
        for _, r in gb.iterrows():
            names = {"en": {norm(r.label)}}
            for l, vs in wdl.get(r.ontology_id, {}).items() if isinstance(r.ontology_id, str) else []:
                if l in sp.langs:
                    names.setdefault(l, set()).update(norm(v) for v in vs)
            for kind in ("any", "relevant"):
                if kind == "relevant" and norm(r.label) in broad_n:
                    continue
                for l, ns in names.items():
                    targets[kind].setdefault(l, set()).update(ns)
        hits = {(kind, k): False for kind in targets for k in KS}
        for key in a.vocab_key.unique():
            src_l = key.split(":", 1)[0]
            for tgt in sp.langs:
                if tgt == src_l:
                    continue
                top = sp.topk(key, tgt, max(KS))
                nb_rows.append(dict(artist_id=aid, source_key=key, target=tgt, neighbours=" | ".join(top)))
                for kind in targets:
                    want = targets[kind].get(tgt, set())
                    for k in KS:
                        if any(norm(t.split(":", 1)[1]) in want for t in top[:k]):
                            hits[(kind, k)] = True
        art.append(dict(artist_id=aid, case=s.case, labelled=aid in labelled, n_in_vocab=a.vocab_key.nunique(),
                        n_gold=len(gb), n_gold_relevant=int((~gb.label.map(norm).isin(broad_n)).sum()),
                        **{f"hit{k}_{kind}": hits[(kind, k)] for kind in targets for k in KS}))
    pd.DataFrame(nb_rows).to_csv(OUT / "neighbours.csv", index=False, encoding="utf-8")
    AH = pd.DataFrame(art)
    AH.to_csv(OUT / "artist_hits.csv", index=False)

    rows = []
    for case in CASES:
        c = AH[(AH.case == case) & AH.labelled]
        for denom, d in (("artists_with_in_vocab_labels", c[c.n_in_vocab > 0]), ("all_labelled_artists", c)):
            for kind in ("any", "relevant"):
                for k in KS:
                    col = f"hit{k}_{kind}"
                    rows.append(dict(case=case, denominator=denom, gold=kind, k=k, n=len(d),
                                     hits=int(d[col].sum()), hit_at_k=d[col].mean() if len(d) else np.nan))
    H = pd.DataFrame(rows).assign(**st)
    H.to_csv(OUT / "hit_at_k.csv", index=False)
    print(H[(H.k == 5)].pivot_table(index="case", columns=["denominator", "gold"], values="hit_at_k").round(3).to_string())


if __name__ == "__main__":
    main()
