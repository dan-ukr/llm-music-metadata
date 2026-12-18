"""E1: descriptive metadata density per case."""
import hashlib
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "E1"
FEAT = ROOT / "data" / "features.parquet"
SHORT = {"Amapiano (control)": "Amapiano (control)", "Asian Underground": "Asian Underground",
         "Kyiv techno/rave (Ukrainian artists only)": "Kyiv techno/rave", "Mahraganat": "Mahraganat",
         "Neoperreo": "Neoperreo"}
ORDER = ["Amapiano (control)", "Neoperreo", "Kyiv techno/rave", "Asian Underground", "Mahraganat"]

COVERAGE = {
    "MBID (confirmed)": lambda f: f.has_mbid,
    ">=1 MB genre": lambda f: f.n_mb_genres.fillna(0) > 0,
    ">=1 MB tag": lambda f: f.n_mb_tags.fillna(0) > 0,
    "Wikidata": lambda f: f.has_wikidata,
    ">=1 Wikipedia article": lambda f: f.n_wiki_langs.fillna(0) > 0,
    "Deezer page": lambda f: f.has_deezer,
    "LB similar artists": lambda f: f.lb_n_similar.fillna(0) > 0,
    "iTunes artist": lambda f: f.has_itunes,
    "MB candidate only (unresolved)": lambda f: f.has_mb_candidate,
}
DEPTH = ["n_mb_tags", "n_mb_genres", "n_mb_relations", "n_wd_statements", "n_wiki_langs",
         "lb_n_similar", "deezer_fans", "lb_listeners"]
LOG = {"deezer_fans", "lb_listeners"}
INK, MUTED, GRID, MARK, SURFACE = "#1f1f1e", "#6b6b68", "#e4e4e0", "#2a78d6", "#fcfcfb"


def larger_page(name, fans):
    """Rule-based duplicate check (no human): Deezer artist search for the exact name (live once, cached via the"""
    import re
    import sys
    import unicodedata
    sys.path.insert(0, str(ROOT / "src" / "corpus"))
    from enrich import Http
    h = getattr(larger_page, "h", None) or Http(ROOT / "data" / "interim" / "cache.sqlite")
    larger_page.h = h
    n = lambda s: " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", s).casefold()).split())
    d = h.get("https://api.deezer.com/search/artist", {"q": name, "limit": 25}) or {}
    best = max(((c["nb_fan"], c["id"]) for c in d.get("data", []) if n(c["name"]) == n(name)), default=(None, None))
    return (best[1], best[0]) if best[0] is not None and best[0] > fans else (None, None)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def populations(f):
    g = f[f.gold_a]
    return {"goldA": g, "excluded": f[~f.gold_a], "confirmed": g[g.id_status == "confirmed"]}


def tables(f, stamp):
    cov, dep = [], []
    for pop, d in populations(f).items():
        for case, g in d.groupby("case"):
            for name, fn in COVERAGE.items():
                k, n = int(fn(g).sum()), len(g)
                lo, hi = wilson(k, n)
                cov.append(dict(population=pop, case=SHORT[case], indicator=name, k=k, n=n,
                                share=k / n, ci_low=lo, ci_high=hi))
            for c in DEPTH:
                v = g[c].dropna()
                dep.append(dict(population=pop, case=SHORT[case], indicator=c, n_with_record=len(v),
                                n_population=len(g), median=v.median() if len(v) else np.nan,
                                q1=v.quantile(.25) if len(v) else np.nan, q3=v.quantile(.75) if len(v) else np.nan,
                                n_zero=int((v == 0).sum())))
    return pd.DataFrame(cov).assign(**stamp), pd.DataFrame(dep).assign(**stamp)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_coverage(cov):
    c = cov[cov.population == "goldA"]
    inds = [i for i in COVERAGE if i != "MB candidate only (unresolved)"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.6), sharey=True, facecolor=SURFACE)
    for ax, ind in zip(axes.flat, inds):
        d = c[c.indicator == ind].set_index("case").loc[ORDER[::-1]]
        y = np.arange(len(d))
        ax.hlines(y, d.ci_low, d.ci_high, color=MARK, alpha=.35, lw=2)
        ax.plot(d.share, y, "o", color=MARK, ms=6, mec=SURFACE, mew=1.5)
        for yi, (k, n) in enumerate(zip(d.k, d.n)):
            ax.annotate(f"{k}/{n}", (1.0, yi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(y, d.index, color=INK)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .5, 1], ["0", "50%", "100%"])
        ax.set_title(ind, fontsize=9, color=INK, loc="left")
        style(ax)
    fig.suptitle("E1 coverage: share of gold-A artists with the record (95% Wilson CI)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_coverage.png", dpi=200)
    plt.close(fig)


def fig_depth(f):
    g = f[f.gold_a].assign(case=lambda d: d.case.map(SHORT))
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.6), sharey=True, facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, col in zip(axes.flat, DEPTH):
        for yi, case in enumerate(ORDER[::-1]):
            v = g.loc[g.case == case, col].dropna().to_numpy(float)
            x = np.log10(v.clip(min=1)) if col in LOG else np.log1p(v)
            ax.plot(x, yi + rng.uniform(-.18, .18, len(x)), "o", color=MARK, ms=3.5, alpha=.55, mec="none")
            if len(x):
                ax.vlines(np.median(x), yi - .3, yi + .3, color=INK, lw=2)
            ax.annotate(f"n={len(x)}", (1.0, yi), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(range(len(ORDER)), ORDER[::-1], color=INK)
        ax.set_title(col + (" (log10)" if col in LOG else " (log1p)"), fontsize=9, color=INK, loc="left")
        style(ax)
    fig.suptitle("E1 depth given presence (gold-A): one dot per artist with the record, bar = median",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_depth.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(FEAT)
    stamp = dict(run_date=time.strftime("%Y-%m-%d"),
                 input_hash=hashlib.sha256(FEAT.read_bytes()).hexdigest()[:12])
    cov, dep = tables(f, stamp)
    cov.to_csv(OUT / "coverage.csv", index=False)
    dep.to_csv(OUT / "depth.csv", index=False)
    low = f[f.gold_a & (f.deezer_fans < 100)][["artist_id", "name", "case", "deezer_fans", "id_status"]].copy()
    low[["larger_same_name_page", "larger_page_fans"]] = [larger_page(n, fans) for n, fans in zip(low.name, low.deezer_fans)]
    low["likely_duplicate_page"] = low.larger_page_fans >= 10 * low.deezer_fans.clip(lower=10)
    low.assign(**stamp).to_csv(OUT / "deezer_low_fans_check.csv", index=False)
    fig_coverage(cov)
    fig_depth(f)
    pv = cov[cov.population == "goldA"].pivot(index="indicator", columns="case", values="share")[ORDER]
    print((pv * 100).round(0).loc[list(COVERAGE)].to_string())
    print("low-fan Deezer pages to check:", len(low))


if __name__ == "__main__":
    main()
