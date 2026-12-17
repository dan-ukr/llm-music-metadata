"""E4 consistent comparison (reviewer point 3). Re-scores the cached E4 answers; no new LLM calls."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import e4  # noqa: E402

KS = (1, 3, 5)
CASES = ["Amapiano (control)", "Neoperreo", "Kyiv techno/rave (Ukrainian artists only)", "Asian Underground", "Mahraganat"]
SHORT = dict(zip(CASES, ["Amapiano", "Neoperreo", "Kyiv", "Asian Underground", "Mahraganat"]))
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def main():
    out = ROOT / "results" / "E4"
    cache = e4.Cache()
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id")
    broad = {e4.norm(b) for b in e4.BROAD}
    qids = sorted(GB.ontology_id.dropna().unique())
    names_of = {}
    for i in range(0, len(qids), 40):
        ents = (cache.get_json(e4.WIKIDATA, {"action": "wbgetentities", "format": "json", "ids": "|".join(qids[i:i + 40]),
                                             "props": "labels|aliases"}) or {}).get("entities", {})
        for q, e in ents.items():
            names_of[q] = {e4.norm(v["value"]) for v in e.get("labels", {}).values()} | \
                          {e4.norm(a["value"]) for al in e.get("aliases", {}).values() for a in al}
    gold = {}
    for aid, g in GB.groupby("artist_id"):
        gold[aid] = [dict(names=({e4.norm(r.label)} | names_of.get(r.ontology_id, set())) - {""},
                          relevant=e4.norm(r.label) not in broad) for _, r in g.iterrows()]

    rows = []
    for l in open(out / "raw_outputs.jsonl", encoding="utf-8"):
        d = json.loads(l)
        p = d["parsed"] if isinstance(d["parsed"], dict) else None
        labs = []
        if p:
            for x in ([p.get("scene")] if isinstance(p.get("scene"), str) else []) + [g for g in (p.get("genres") or []) if isinstance(g, str)]:
                n = e4.norm(re.sub(r"\([^)]*\)", " ", x))
                if n and n not in [e4.norm(re.sub(r"\([^)]*\)", " ", y)) for y in labs]:
                    labs.append(x)
        rows.append(dict(artist_id=d["artist_id"], model=d["model"], mode=d["mode"], rep=d["rep"], parsed=p is not None,
                         known=bool(p and p.get("known") is True), labels=labs))
    R = pd.DataFrame(rows)
    ok = R[R.parsed].groupby(["artist_id", "model", "mode"]).rep.nunique()
    full = ok[ok >= 2].reset_index().groupby("artist_id").size()
    n_cells = R.model.nunique() * 2
    same = sorted(a for a, n in full.items() if n == n_cells and ST.status.get(a) == "labelled" and ST.gold_a.get(a))
    print("artists in the common set:", len(same), "of", int(((ST.status == "labelled") & ST.gold_a).sum()), "labelled")

    def match(pred, g):
        n = e4.norm(re.sub(r"\([^)]*\)", " ", pred))
        if n in g["names"]:
            return True
        return g["relevant"] and any(len(x) >= 4 and re.search(rf"(?<!\w){re.escape(x)}(?!\w)", n) for x in g["names"])

    per = []
    for (aid, m, mode), g in R[R.artist_id.isin(same)].groupby(["artist_id", "model", "mode"]):
        g = g[g.parsed]
        abstain_votes = (~g.known).sum() >= 2
        c = Counter(x for labs in g.labels for x in dict.fromkeys(e4.norm(re.sub(r"\([^)]*\)", " ", y)) for y in labs))
        first = {}
        for labs in g.sort_values("rep").labels:
            for y in labs:
                first.setdefault(e4.norm(re.sub(r"\([^)]*\)", " ", y)), y)
        order = [first[n] for n in sorted(first, key=lambda n: (list(first).index(n))) if c[n] >= 2]
        gl = gold[aid]
        for K in KS:
            pred = [] if abstain_votes else order[:K]
            hit_pred = [any(match(p, x) for x in gl) for p in pred]
            rec_any = [any(match(p, x) for p in pred) for x in gl]
            rel = [x for x in gl if x["relevant"]]
            rec_rel = [any(match(p, x) for p in pred) for x in rel]
            per.append(dict(artist_id=aid, case=ST.case[aid], model=m.split("/")[1], mode=mode, K=K, answered=len(pred) > 0,
                            n_pred=len(pred), precision=np.mean(hit_pred) if pred else np.nan,
                            recall=np.mean(rec_any) if gl else np.nan,
                            precision_relevant=np.mean([any(match(p, x) for x in rel) for p in pred]) if pred and rel else (0.0 if pred else np.nan),
                            recall_relevant=np.mean(rec_rel) if rel else np.nan,
                            any_k_relevant=bool(any(rec_rel)) if rel else False, n_gold=len(gl), n_gold_relevant=len(rel)))
    P = pd.DataFrame(per)
    P.to_csv(out / "consistent_per_artist.csv", index=False)

    rng = np.random.default_rng(0)
    agg = []
    for (m, mode, K), d in P.groupby(["model", "mode", "K"]):
        for case in CASES + ["ALL"]:
            x = d if case == "ALL" else d[d.case == case]
            a = x[x.answered]
            prec, rec_ans = a.precision.mean(), a.recall.mean()
            f1 = 2 * prec * rec_ans / (prec + rec_ans) if prec + rec_ans else 0.0
            row = dict(model=m, mode=mode, K=K, case=SHORT.get(case, case), n=len(x), coverage=x.answered.mean(),
                       abstention=1 - x.answered.mean(), precision=prec, recall_all=x.recall.fillna(0).where(x.answered, 0).mean(),
                       recall_answered=rec_ans, f1_answered=f1,
                       precision_relevant=a.precision_relevant.mean(), recall_relevant_all=x.recall_relevant.fillna(0).where(x.answered, 0).mean(),
                       any_k_relevant=x.any_k_relevant.mean(), mean_predictions=a.n_pred.mean())
            if case == "ALL":
                bs = {k: [] for k in ("precision", "recall_all", "coverage")}
                ids = x.artist_id.to_numpy()
                for _ in range(1000):
                    s = x.iloc[rng.integers(0, len(x), len(x))]
                    bs["precision"].append(s[s.answered].precision.mean())
                    bs["recall_all"].append(s.recall.fillna(0).where(s.answered, 0).mean())
                    bs["coverage"].append(s.answered.mean())
                for k, v in bs.items():
                    row[f"{k}_ci"] = f"[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]"
            agg.append(row)
    AG = pd.DataFrame(agg)
    AG.to_csv(out / "consistent_metrics.csv", index=False)
    pd.Series(same, name="artist_id").to_csv(out / "consistent_artist_set.csv", index=False)
    print(AG[(AG.case == "ALL") & (AG.K == 3)][["model", "mode", "n", "coverage", "precision", "recall_all", "recall_answered",
                                                 "f1_answered", "precision_relevant", "any_k_relevant"]].round(3).to_string(index=False))

    d = AG[(AG.K == 3) & (AG["mode"] == "b") & (AG.case != "ALL")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True, facecolor="#fcfcfb")
    models = sorted(d.model.unique())
    for ax, metric in zip(axes, ("coverage", "precision", "recall_all")):
        for i, m in enumerate(models):
            x = d[d.model == m].set_index("case").reindex(list(SHORT.values()))
            ax.plot(x[metric], np.arange(5) + (i - 1.5) * 0.12, "o", color=PAL[i], ms=6, label=m)
        ax.set_yticks(range(5), list(SHORT.values()), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_title({"coverage": "coverage (answered share)", "precision": "precision (answered artists)",
                      "recall_all": "recall (all artists; abstention = 0)"}[metric], fontsize=9, loc="left")
        ax.grid(axis="x", color="#e4e4e0")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"E4 consistent comparison: {len(same)} common artists, mode b, at most 3 labels", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig_consistent.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
