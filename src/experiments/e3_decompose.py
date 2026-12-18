"""E3 decomposition: vocabulary failures vs mapping failures. Uses src/experiments/e3.py (unchanged baseline)
for the embedding space and gold-label names; cache only, no network."""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "experiments"))
import e3  # noqa: E402

KS = (1, 5, 10)


def main():
    sp = e3.Space()
    db = sqlite3.connect(e3.CACHE, timeout=120)
    OL = pd.read_csv(ROOT / "results" / "E3" / "oov_labels.csv")
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv")
    wdl = e3.wikidata_labels(db, sorted(GB.ontology_id.dropna().unique()), sp.langs)
    broad = {e3.norm(b) for b in e3.BROAD}
    vocab = set(sp.keys)

    rows, pairs = [], []
    for _, s in ST[ST.gold_a & (ST.status == "labelled")].iterrows():
        aid = s.artist_id
        a = OL[OL.artist_id == aid]
        src = sorted(a[a.in_vocab].vocab_key.unique())
        gb = GB[GB.artist_id == aid]
        for kind in ("any", "relevant"):
            names = {}
            for _, r in gb.iterrows():
                if kind == "relevant" and e3.norm(r.label) in broad:
                    continue
                cand = {"en": {r.label}}
                if isinstance(r.ontology_id, str):
                    for l, vs in wdl.get(r.ontology_id, {}).items():
                        if l in sp.langs:
                            cand.setdefault(l, set()).update(vs)
                for l, vs in cand.items():
                    for v in vs:
                        key = sp.lookup(l, v)
                        if key:
                            names.setdefault(l, set()).add(key)
            evaluable, hit = False, {k: False for k in KS}
            for skey in src:
                sl = skey.split(":", 1)[0]
                for tl in sp.langs:
                    if tl == sl or not names.get(tl):
                        continue
                    evaluable = True
                    top = sp.topk(skey, tl, max(KS))
                    ph = {k: bool(set(top[:k]) & names[tl]) for k in KS}
                    pairs.append(dict(artist_id=aid, case=s.case, gold=kind, source_key=skey, target=tl,
                                      gold_keys=" | ".join(sorted(names[tl])), identity_pair=any(g.split(":", 1)[1] == skey.split(":", 1)[1] for g in names[tl]),
                                      **{f"hit@{k}": ph[k] for k in KS}))
                    for k in KS:
                        hit[k] |= ph[k]
            for k in KS:
                if not len(a):
                    c = "A no labels"
                elif not src:
                    c = "B source OOV"
                elif not evaluable:
                    c = "C gold not in target vocabulary"
                elif not hit[k]:
                    c = "D mapping miss"
                else:
                    c = "E hit"
                rows.append(dict(artist_id=aid, case=s.case, gold=kind, k=k, outcome=c,
                                 n_source_in_vocab=len(src), n_gold_in_vocab=sum(len(v) for v in names.values())))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "results" / "E3" / "decomposition_artists.csv", index=False)
    S = D.groupby(["gold", "k", "case", "outcome"]).size().unstack(fill_value=0).reset_index()
    S.to_csv(ROOT / "results" / "E3" / "decomposition_summary.csv", index=False)
    P = pd.DataFrame(pairs)
    P.to_csv(ROOT / "results" / "E3" / "mapping_pairs.csv", index=False)
    acc = []
    for kind in ("any", "relevant"):
        for sub, d in (("all evaluable pairs", P[P.gold == kind]), ("identity pairs (same string)", P[(P.gold == kind) & P.identity_pair]),
                       ("non-identity pairs", P[(P.gold == kind) & ~P.identity_pair])):
            acc.append(dict(gold=kind, pairs=sub, n=len(d), artists=d.artist_id.nunique(),
                            **{f"hit@{k}": d[f"hit@{k}"].mean() if len(d) else np.nan for k in KS}))
    AC = pd.DataFrame(acc)
    AC.to_csv(ROOT / "results" / "E3" / "mapping_accuracy.csv", index=False)
    print(S[S.k == 5].to_string(index=False))
    print(AC.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
