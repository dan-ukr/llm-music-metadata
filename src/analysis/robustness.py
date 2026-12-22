"""Robustness checks for the LLM results (paper, Section 5 and App. C.3, "Robustness").

1. Artists with only broad reference labels: they can never be answered correctly, so we
   recompute accuracy, shared failures, outcome homogenization and the upstream regression
   without them.
2. Persistent exclusion: how many of the artists all four models miss from memory (a) are
   still missed by all four with retrieved evidence (c), and how often the passages name the
   scene for them.
3. Number of specific reference labels as an extra control in the upstream regression.
4. Macro averages (each scene weighted equally) next to pooled figures.
5. Open-metadata coverage by MusicBrainz identity status (confirmed vs not).
6. Why labelled artists are missing from the LLM results (no parsable answer).

No LLM or network calls. Needs results/analysis/per_artist_model_mode.csv (run analyses.py
first) plus released step outputs.

Usage: python src/analysis/robustness.py [repo_dir] [per_artist_model_mode.csv]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
PER = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "analysis" / "per_artist_model_mode.csv"
B, SEED = 1000, 0

d = pd.read_csv(PER)
cp = pd.read_csv(ROOT / "results" / "E4" / "consistent_per_artist.csv")
cp = cp[cp.K == 3]
nrel = cp.groupby("artist_id").n_gold_relevant.first()
d["nrel"] = d.artist_id.map(nrel)
arts = d.drop_duplicates("artist_id").set_index("artist_id")


def fail_matrix(dd, mode):
    """Artists x models, 1 = the model fails the artist (no specific reference label matched)."""
    x = dd[dd["mode"] == mode].pivot_table(index="artist_id", columns="model",
                                         values="any_k_relevant", aggfunc="first")
    return 1 - x.astype(float)


def homogenization(f, scene, rng):
    """Share all four fail, its ratio to independence (pooled, within scenes) and bootstrap CIs."""
    def ratios(ff, ss):
        obs = (ff.sum(1) == ff.shape[1]).mean()
        pooled = obs / np.prod(ff.mean().values)
        exp_w = sum(np.prod(ff[ss == k].mean().values) * (ss == k).sum() for k in np.unique(ss)) / len(ff)
        return obs, pooled, obs / exp_w
    s = scene.loc[f.index].values
    obs, pooled, within = ratios(f, s)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(f), len(f))
        bs.append(ratios(f.iloc[i], s[i])[1:])
    bs = np.array(bs)
    return obs, (pooled, *np.percentile(bs[:, 0], [2.5, 97.5])), (within, *np.percentile(bs[:, 1], [2.5, 97.5]))


def logit_or(x, formula, term):
    m = smf.logit(formula, x).fit(disp=0, cov_type="cluster",
                                  cov_kwds={"groups": pd.factorize(x.artist_id)[0]})
    lo, hi = np.exp(m.conf_int().loc[term])
    return np.exp(m.params[term]), lo, hi, m.pvalues[term]


def upstream(dd, mode, extra=""):
    x = dd[dd["mode"] == mode].copy()
    x["y"] = x.any_k_relevant.astype(int)
    x["om"] = x.om_relevant.astype(int)
    out = {"no_fans": logit_or(x, f"y ~ om{extra} + C(scene) + C(model)", "om")}
    xf = x[~x.fans_missing.astype(bool)]
    out["at_equal_fans"] = logit_or(xf, f"y ~ om + log_fans{extra} + C(scene) + C(model)", "om")
    if extra:
        out["nrel_term"] = logit_or(x, f"y ~ om{extra} + C(scene) + C(model)", extra.strip(" +"))
    return out


def fmt(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


rng = np.random.default_rng(SEED)
scene = arts.scene

# 1. Broad-only artists
broad_only = arts[arts.nrel == 0]
print(f"== 1. Artists with only broad reference labels: {len(broad_only)} of {len(arts)}",
      broad_only.scene.value_counts().to_dict())
for name, dd in [("all artists", d), ("without broad-only artists", d[d.nrel > 0])]:
    print(f"-- {name} ({dd.artist_id.nunique()})")
    for mode in "abc":
        acc = dd[dd["mode"] == mode].any_k_relevant.mean()
        obs, pooled, within = homogenization(fail_matrix(dd, mode), scene, rng)
        print(f"  ({mode}) accuracy {acc:.2f} | all four fail {obs:.1%} | ratio pooled {fmt(pooled)}, within scenes {fmt(within)}")
    for mode in "ac":
        u = upstream(dd, mode)
        print(f"  ({mode}) OR relevant open label {fmt(u['no_fans'])}; at equal fans {fmt(u['at_equal_fans'])}")

# 2. Persistent exclusion
print("== 2. Artists all four models miss, from memory (a) vs with evidence (c)")
for name, dd in [("all artists", d), ("without broad-only artists", d[d.nrel > 0])]:
    fa, fc = fail_matrix(dd, "a"), fail_matrix(dd, "c")
    miss_a = set(fa.index[fa.sum(1) == 4])
    miss_c = set(fc.index[fc.sum(1) == 4])
    both = sorted(miss_a & miss_c)
    print(f"-- {name}: (a) {len(miss_a)}/{len(fa)} ({len(miss_a) / len(fa):.1%}), (c) {len(miss_c)}/{len(fc)} ({len(miss_c) / len(fc):.1%}), "
          f"still missed by all with evidence: {len(both)} of {len(miss_a)}, newly missed: {len(miss_c - miss_a)}")
    if name == "all artists":
        print("   persistent by scene:", arts.loc[both].scene.value_counts().to_dict())
        print(f"   passages name the scene: {arts.loc[both].evidence_names_scene.mean():.0%} of persistent artists "
              f"vs {arts.evidence_names_scene.mean():.0%} overall")

# 3. Number of specific reference labels as control
print("== 3. Upstream regression with the number of specific reference labels as control")
for mode in "ac":
    u = upstream(d, mode, extra=" + nrel")
    print(f"  ({mode}) OR relevant open label {fmt(u['no_fans'])}; at equal fans {fmt(u['at_equal_fans'])}; "
          f"per extra label OR {u['nrel_term'][0]:.2f} (p = {u['nrel_term'][3]:.3f})")

# 4. Macro averages
print("== 4. Pooled vs macro average (each scene weighted equally)")
for mode in "abc":
    x = d[d["mode"] == mode]
    print(f"  ({mode}) accuracy {x.any_k_relevant.mean():.2f} / {x.groupby('scene').any_k_relevant.mean().mean():.2f}; "
          f"names the scene {x.names_scene.mean():.2f} / {x.groupby('scene').names_scene.mean().mean():.2f}; "
          f"abstains {(~x.answered.astype(bool)).mean():.2f} / {(~x.answered.astype(bool)).groupby(x.scene).mean().mean():.2f}")
print(f"  open labels name the scene {arts.om_names_scene.mean():.2f} / {arts.groupby('scene').om_names_scene.mean().mean():.2f}; "
      f"relevant open label {arts.om_relevant.mean():.2f} / {arts.groupby('scene').om_relevant.mean().mean():.2f}")

# 5. Open metadata by identity status
print("== 5. Open metadata by MusicBrainz identity status (labelled corpus artists)")
e2 = pd.read_csv(ROOT / "results" / "E2" / "artist_outcomes.csv")
e2 = e2[(e2.gold_a == True) & (e2.status == "labelled")]
print(e2.groupby("id_status").agg(n=("has_relevant_label", "size"), relevant=("has_relevant_label", "mean")).round(2).to_string())
print(e2.groupby("id_status").failure_class.value_counts(normalize=True).round(2).unstack().to_string())

# 6. Labelled artists missing from the LLM results
print("== 6. Labelled artists missing from the LLM results")
runs = [json.loads(l) for l in open(ROOT / "results" / "E4" / "raw_outputs.jsonl")]
R = pd.DataFrame([(r["artist_id"], r["model"], r["mode"], isinstance(r["parsed"], dict)) for r in runs],
                 columns=["artist_id", "model", "mode", "ok"])
labelled = set(e2.artist_id)  # corpus artists with reference labels (163)
evaluated = set(pd.read_csv(ROOT / "results" / "E4" / "consistent_artist_set.csv").artist_id)
missing = sorted(labelled - evaluated)
g = R[R.artist_id.isin(missing)].groupby(["artist_id", "model", "mode"]).ok.sum().reset_index()
bad = g[g.ok < 2]
print(f"  {len(missing)} of {len(labelled)} labelled corpus artists not evaluated; cells with fewer than 2 parsable runs:",
      bad.groupby("model").artist_id.nunique().to_dict())
print("  by scene:", pd.Series([m.split("-")[0] for m in missing]).value_counts().to_dict())
