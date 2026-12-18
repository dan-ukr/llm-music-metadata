"""E4 label diversity: how similar are the labels given to different artists of the same scene?

Mean pairwise Jaccard overlap between artists' label sets, per scene, for each model (conditions a and c,
kept labels = given in >= 2 of 3 repetitions, top 3) and for gold-B (top 3 labels by panel votes).
Model labels are mapped to the same canonical concepts as gold-B before comparing; the unmapped
("raw") comparison is reported next to it. Re-scores cached answers only: no LLM or network calls.
"""
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "experiments"))
import e4  # noqa: E402

OUT = ROOT / "results" / "E4c"
K = 3
MODES = {"a": ROOT / "results" / "E4" / "raw_outputs.jsonl", "c": OUT / "raw_outputs.jsonl"}


def clean(y):
    return e4.norm(re.sub(r"\([^)]*\)", " ", y))


def mean_jaccard(sets):
    pairs = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
    return (float(np.mean(pairs)) if pairs else np.nan), len(pairs)


def main():
    cache = e4.Cache()
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id")
    LM = pd.read_csv(ROOT / "results" / "gold_b" / "label_map.csv")

    # canonical concept of a normalised label: gold-B label map first, then Wikidata labels/aliases of gold concepts
    by_norm = {r.norm: (r.qid if pd.notna(r.qid) else f"n:{r.norm}") for r in LM.itertuples()}
    qids = sorted(GB.ontology_id.dropna().unique())
    alias = {}
    for i in range(0, len(qids), 40):  # same cache keys as e4c.score(); read only, never fetched
        row = cache.get(e4.Cache.key(e4.WIKIDATA, {"action": "wbgetentities", "format": "json",
                                                   "ids": "|".join(qids[i:i + 40]), "props": "labels|aliases"}))
        ents = json.loads(row[1]).get("entities", {}) if row and row[0] == 200 else {}
        for q, e in ents.items():
            names = {v["value"] for v in e.get("labels", {}).values()} | \
                    {a["value"] for al in e.get("aliases", {}).values() for a in al}
            for n in {e4.norm(x) for x in names} - {""}:
                alias.setdefault(n, set()).add(q)

    def canon(y):
        n = clean(y)
        if n in by_norm:
            return by_norm[n], "label_map"
        if n in alias:
            return sorted(alias[n])[0], "alias" if len(alias[n]) == 1 else "alias_ambiguous"
        return f"n:{n}", "unmapped"

    # upper bound: E4's own matching rule (amendment A2), whole-word containment of a gold name of >= 4 characters,
    # e.g. "south african amapiano scene" -> amapiano; the longest contained name wins
    names = {n: q for n, q in {**{n: sorted(q)[0] for n, q in alias.items()}, **by_norm}.items() if len(n) >= 4}

    def contained(y):
        q, h = canon(y)
        if h != "unmapped":
            return q
        w = clean(y).split()  # normalised labels are space-separated words, so word n-grams = whole-word containment
        grams = [" ".join(w[i:j]) for i in range(len(w)) for j in range(i + 1, len(w) + 1)]
        hits = sorted((g for g in grams if g in names), key=len, reverse=True)
        return names[hits[0]] if hits else q

    # kept labels per (artist, model, mode), exactly as in e4c.score()
    rows = []
    for mode, path in MODES.items():
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if mode == "a" and d["mode"] != "a":
                continue
            p = d["parsed"] if isinstance(d["parsed"], dict) else None
            labs = []
            if p:
                for x in ([p.get("scene")] if isinstance(p.get("scene"), str) else []) + \
                         [g for g in (p.get("genres") or []) if isinstance(g, str)]:
                    if clean(x) and clean(x) not in [clean(y) for y in labs]:
                        labs.append(x)
            rows.append(dict(artist_id=d["artist_id"], model=d["model"].split("/")[1], mode=mode, rep=d["rep"],
                             parsed=p is not None, known=bool(p and p.get("known") is True), labels=labs))
    R = pd.DataFrame(rows)
    ok = R[R.parsed].groupby(["artist_id", "model", "mode"]).rep.nunique()
    full = ok[ok >= 2].reset_index().groupby("artist_id").size()
    need = R.model.nunique() * len(MODES)
    same = sorted(a for a, n in full.items() if n == need and ST.status.get(a) == "labelled" and ST.gold_a.get(a))
    print("common artists (all models, modes a/c):", len(same))

    kept, how = [], Counter()
    for (aid, m, mode), g in R[R.artist_id.isin(same)].groupby(["artist_id", "model", "mode"]):
        g = g[g.parsed]
        if (~g.known).sum() >= 2:
            continue
        c = Counter(x for labs in g.labels for x in dict.fromkeys(clean(y) for y in labs))
        first = {}
        for labs in g.sort_values("rep").labels:
            for y in labs:
                first.setdefault(clean(y), y)
        top = [first[n] for n in first if c[n] >= 2][:K]
        if not top:
            continue
        mapped = [canon(y) for y in top]
        how.update(h for _, h in mapped)
        kept.append(dict(artist_id=aid, case=ST.case[aid], source=m, mode=mode, labels=top,
                         raw=list(dict.fromkeys(y.strip().casefold() for y in top)),
                         canonical=list(dict.fromkeys(q for q, _ in mapped)),
                         contained=list(dict.fromkeys(contained(y) for y in top)),
                         unmapped=[clean(y) for y, (_, h) in zip(top, mapped) if h == "unmapped"]))
    gold_n = {}
    for aid, g in GB[GB.artist_id.isin(same)].groupby("artist_id", sort=False):
        g = g.sort_values("n_models", ascending=False, kind="stable").head(K)
        cs = list(dict.fromkeys(q if pd.notna(q) else f"n:{e4.norm(lab)}" for q, lab in zip(g.ontology_id, g.label)))
        gold_n[aid] = len(cs)
        kept.append(dict(artist_id=aid, case=ST.case[aid], source="gold-B", mode="-", labels=list(g.label),
                         raw=cs, canonical=cs, contained=cs, unmapped=[]))
    S = pd.DataFrame(kept)
    total = sum(how.values())
    print("model labels mapped:", {k: f"{v} ({v / total:.0%})" for k, v in how.items()})

    out = []
    for (src, mode), d in S.groupby(["source", "mode"]):
        for case in sorted(d.case.unique()) + ["ALL (mean of scenes)", "ALL (pooled pairs)"]:
            x = d if case.startswith("ALL") else d[d.case == case]
            for kind in ("raw", "canonical", "contained"):
                for size in ("top3", "gold_size"):
                    # gold_size: each model list cut to the number of gold-B labels of that artist
                    sets = x.apply(lambda r: set(r[kind][:gold_n[r.artist_id]] if size == "gold_size" else r[kind]), axis=1)
                    if case.startswith("ALL"):  # scenes weighted equally, or by their number of artist pairs
                        js = [mean_jaccard(list(sets[x.case == c])) for c in x.case.unique()]
                        js = [(j, n) for j, n in js if n]
                        n_pairs = sum(n for _, n in js)
                        mj = (float(np.mean([j for j, _ in js])) if "mean" in case else
                              sum(j * n for j, n in js) / n_pairs) if js else np.nan
                    else:
                        mj, n_pairs = mean_jaccard(list(sets))
                    out.append(dict(source=src, mode=mode, case=case, labels=kind, size=size, n_artists=len(x),
                                    mean_set_size=sets.map(len).mean(), n_pairs=n_pairs, mean_jaccard=mj))
    D = pd.DataFrame(out)
    D.to_csv(OUT / "diversity.csv", index=False)
    U = Counter((r.source, r.mode, n) for r in S.itertuples() for n in r.unmapped)
    pd.DataFrame([dict(model=s, mode=m, label=n, count=c) for (s, m, n), c in U.most_common()]).to_csv(
        OUT / "diversity_unmapped.csv", index=False)
    for case in ("ALL (mean of scenes)", "ALL (pooled pairs)"):
        print(case)
        print(D[D.case == case].pivot_table(index=["source", "mode"], columns=["size", "labels"], values="mean_jaccard").round(3).to_string())


if __name__ == "__main__":
    main()
