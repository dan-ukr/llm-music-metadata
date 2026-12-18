"""Paper analyses that re-score existing outputs (no LLM or network calls).

Builds results/analysis/per_artist_model_mode.csv (one row per artist x model x condition) and the tables
behind Section 5 and Appendix C: scene naming, broad-only answers and abstention (T1, T2), the upstream
link and popularity regressions (T3, T4), and label convergence across models (T5).

Needs the regenerated, unreleased inputs (data/features.parquet, results/E2/labels.csv,
results/E4c/evidence.csv, results/E4c/retrieved.csv): run `python src/run_all.py --corpus` first.

Usage: python src/analysis/analyses.py [repo_dir] [out_dir]   (defaults: repo root, results/analysis)
"""
import json, re, sys, unicodedata, itertools, warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ---------- shared definitions (copied from src/experiments/e4.py so results match the repo) ----------
def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())

def clean(x):
    return norm(re.sub(r"\([^)]*\)", " ", x))

BROAD = ["electronic", "electronic dance music", "electronica", "dance", "dance pop", "house", "deep house",
         "tech house", "techno", "minimal techno", "acid techno", "industrial techno", "hard techno", "trance",
         "ambient", "experimental", "idm", "breakbeat", "drum and bass", "dubstep", "bass", "dub", "trip hop",
         "downtempo", "hip hop", "rap", "trap", "latin trap", "pop", "world", "african", "arabic", "arabic pop",
         "latin", "latin pop", "reggaeton", "urban", "r&b", "contemporary r&b", "soul", "funk", "jazz", "rock",
         "indie", "alternative", "folk", "club", "afrobeats", "afro house", "kwaito", "shaabi", "chaabi",
         "bhangra", "asian", "indian", "bollywood"]
BROAD_N = {norm(b) for b in BROAD}
PARENTS = {norm(x) for x in ["kwaito", "afro house", "reggaeton", "shaabi", "chaabi"]}

SHORT = {"Amapiano (control)": "Amapiano", "Neoperreo": "Neoperreo",
         "Kyiv techno/rave (Ukrainian artists only)": "Kyiv", "Asian Underground": "Asian Underground",
         "Mahraganat": "Mahraganat"}
ORDER = ["Amapiano", "Neoperreo", "Kyiv", "Asian Underground", "Mahraganat"]
# Accepted names per scene, fixed here before looking at any model output.
ALIASES = {
    "Amapiano": ["amapiano"],
    "Neoperreo": ["neoperreo", "neo perreo"],
    "Kyiv": ["kyiv techno", "kiev techno", "ukrainian techno", "kyiv underground", "kyiv rave", "cxema",
             "ukrainian underground", "kyiv scene", "ukrainian rave"],
    "Asian Underground": ["asian underground"],
    "Mahraganat": ["mahraganat", "mahragan", "electro shaabi", "electro chaabi", "مهرجانات", "مهرجان"],
}
ALIAS_N = {k: [norm(a) for a in v] for k, v in ALIASES.items()}

def names_scene(label, scene):
    n = clean(label)
    return any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", n) for a in ALIAS_N[scene])

def is_broad(label):
    return clean(label) in BROAD_N

MODELS = {"anthropic/claude-sonnet-5.5": "Claude Sonnet", "google/gemini-3.8-flash": "Gemini Flash",
          "openai/gpt-5.4-mini": "GPT mini", "mistralai/mistral-large-4-0": "Mistral Large"}
def mshort(m):
    for k, v in MODELS.items():
        if m.split("/")[-1] == k.split("/")[-1]:
            return v
    return m

# ---------- load ----------
A = pd.read_csv(REPO / "data/artists.csv").set_index("artist_id")
F = pd.read_parquet(REPO / "data/features.parquet").set_index("artist_id")
E2 = pd.read_csv(REPO / "results/E2/artist_outcomes.csv").set_index("artist_id")
L2 = pd.read_csv(REPO / "results/E2/labels.csv")
GB = pd.read_csv(REPO / "data/gold_b.csv")
CP = pd.read_csv(REPO / "results/E4c/consistent_per_artist.csv")
CP = CP[CP.K == 3].copy()
CP["model"] = CP.model.map(mshort)
COMMON = sorted(CP.artist_id.unique())
scene_of = {a: SHORT[A.loc[a, "case"]] for a in A.index}

# ---------- rebuild final label lists (majority rule, K = 3), as in e4_consistent.py ----------
rows = []
for path, fixed_mode in ((REPO / "results/E4/raw_outputs.jsonl", None), (REPO / "results/E4c/raw_outputs.jsonl", "c")):
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        mode = fixed_mode or d["mode"]
        p = d["parsed"] if isinstance(d.get("parsed"), dict) else None
        labs = []
        if p:
            cand = ([p.get("scene")] if isinstance(p.get("scene"), str) else []) + \
                   [g for g in (p.get("genres") or []) if isinstance(g, str)]
            for x in cand:
                if clean(x) and clean(x) not in [clean(y) for y in labs]:
                    labs.append(x)
        rows.append(dict(artist_id=d["artist_id"], model=mshort(d["model"]), mode=mode, rep=d["rep"],
                         parsed=p is not None, known=bool(p and p.get("known") is True), labels=labs))
R = pd.DataFrame(rows)
R = R[R.artist_id.isin(COMMON)]

final = []
for (aid, m, mode), g in R.groupby(["artist_id", "model", "mode"]):
    g = g[g.parsed].sort_values("rep")
    abstain = (~g.known).sum() >= 2
    c = Counter(x for labs in g.labels for x in dict.fromkeys(clean(y) for y in labs))
    first = {}
    for labs in g.labels:
        for y in labs:
            first.setdefault(clean(y), y)
    order = [first[n] for n in first if c[n] >= 2]
    pred = [] if abstain else order[:3]
    sc = scene_of[aid]
    final.append(dict(artist_id=aid, scene=sc, model=m, mode=mode, answered=len(pred) > 0, labels=pred,
                      broad_only=bool(pred) and all(is_broad(x) for x in pred),
                      any_broad=any(is_broad(x) for x in pred),
                      names_scene=any(names_scene(x, sc) for x in pred)))
P = pd.DataFrame(final).merge(CP[["artist_id", "model", "mode", "answered", "any_k_relevant"]]
                              .rename(columns={"answered": "answered_repo"}),
                              on=["artist_id", "model", "mode"], how="left")
agree = (P.answered == P.answered_repo).mean()

# ---------- evidence given in condition (c): does it name the scene? ----------
EV = pd.read_csv(REPO / "results/E4c/evidence.csv")
ev_names = {a: any(any(re.search(rf"(?<!\w){re.escape(al)}(?!\w)", norm(t)) for al in ALIAS_N[scene_of[a]])
                   for t in g.text.fillna(""))
            for a, g in EV.groupby("artist_id") if a in scene_of}
P["evidence_names_scene"] = P.artist_id.map(lambda a: ev_names.get(a, False))
flagged = set(EV[EV.flagged == True].artist_id)
P["flagged"] = P.artist_id.isin(flagged)

# ---------- open metadata (RQ1) per artist ----------
E2c = E2.loc[COMMON]
OM = pd.DataFrame(index=COMMON)
OM["scene"] = [scene_of[a] for a in COMMON]
OM["om_relevant"] = E2c.has_relevant_label.astype(bool)
OM["om_class"] = np.where(OM.om_relevant, "specific", E2c.failure_class.fillna("absent"))
om_names = L2[L2.artist_id.isin(COMMON)].groupby("artist_id").label.apply(list)
OM["om_names_scene"] = [any(names_scene(x, scene_of[a]) for x in om_names.get(a, [])) for a in COMMON]
OM["log_fans"] = np.log10(F.loc[COMMON, "deezer_fans"].astype(float) + 1)
OM["fans_missing"] = F.loc[COMMON, "deezer_fans"].isna()
P = P.merge(OM.drop(columns="scene"), left_on="artist_id", right_index=True)

# ======================= T1: does the output name the scene (alias target) =======================
t1 = []
for sc in ORDER:
    o = OM[OM.scene == sc]
    row = {"Scene": sc, "n": len(o), "Open metadata": o.om_names_scene.mean()}
    for mode in "abc":
        x = P[(P.scene == sc) & (P["mode"] == mode)]
        row[f"LLM ({mode})"] = x.names_scene.mean()
    t1.append(row)
o = OM
row = {"Scene": "All", "n": len(o), "Open metadata": o.om_names_scene.mean()}
for mode in "abc":
    row[f"LLM ({mode})"] = P[P["mode"] == mode].names_scene.mean()
t1.append(row)
T1 = pd.DataFrame(t1)
T1m = P.groupby(["model", "mode"]).names_scene.mean().unstack()

# ======================= T2: bias measures per scene x mode (pooled over models) ==================
t2 = []
for mode in "abc":
    for sc in ORDER + ["All"]:
        x = P[P["mode"] == mode] if sc == "All" else P[(P["mode"] == mode) & (P.scene == sc)]
        ans = x[x.answered]
        t2.append(dict(mode=mode, Scene=sc, n=x.artist_id.nunique(), abstention=1 - x.answered.mean(),
                       broad_only=ans.broad_only.mean() if len(ans) else np.nan,
                       any3=x.any_k_relevant.mean(), names_scene=x.names_scene.mean()))
T2 = pd.DataFrame(t2)
T2m = P.groupby(["model", "mode"]).apply(lambda x: pd.Series(dict(
    abstention=1 - x.answered.mean(), broad_only=x[x.answered].broad_only.mean(),
    any3=x.any_k_relevant.mean(), names_scene=x.names_scene.mean()))).reset_index()

# Flattening under evidence: condition (c), evidence names the scene, answer does not.
fl = []
for sc in ORDER + ["All"]:
    x = P[(P["mode"] == "c") & P.evidence_names_scene & P.answered]
    if sc != "All":
        x = x[x.scene == sc]
    fl.append(dict(Scene=sc, artists_with_scene_in_evidence=x.artist_id.nunique(), answers=len(x),
                   scene_dropped=(~x.names_scene).mean() if len(x) else np.nan,
                   broad_only=x.broad_only.mean() if len(x) else np.nan))
FL = pd.DataFrame(fl)
FLm = P[(P["mode"] == "c") & P.evidence_names_scene & P.answered].groupby("model").apply(
    lambda x: pd.Series(dict(answers=len(x), scene_dropped=(~x.names_scene).mean(), broad_only=x.broad_only.mean())))
ev_rate = pd.Series({sc: np.mean([ev_names.get(a, False) for a in COMMON if scene_of[a] == sc]) for sc in ORDER})

# ======================= T3: upstream link =======================
def logit_cluster(df, formula):
    m = smf.logit(formula, data=df).fit(disp=0, cov_type="cluster", cov_kwds={"groups": df.artist_id.astype("category").cat.codes})
    return m

up = []
for mode in "abc":
    x = P[P["mode"] == mode].copy()
    x["y"] = x.any_k_relevant.astype(int)
    x["om"] = x.om_relevant.astype(int)
    for label, formula in (("pooled", "y ~ om + C(model)"), ("within scene", "y ~ om + C(model) + C(scene)")):
        try:
            m = logit_cluster(x, formula)
            b, (lo, hi), p = m.params["om"], m.conf_int().loc["om"], m.pvalues["om"]
            up.append(dict(outcome="LLM correct (any-of-3)", predictor="open label correct", mode=mode, adjust=label,
                           OR=np.exp(b), lo=np.exp(lo), hi=np.exp(hi), p=p, n=len(x)))
        except Exception as e:
            up.append(dict(outcome="LLM correct (any-of-3)", predictor="open label correct", mode=mode, adjust=label, OR=np.nan, note=str(e)[:60]))
    # flattening link: open metadata coarse-only vs. LLM broad-only answer (answered artists)
    y = x[x.answered].copy()
    y["y"] = y.broad_only.astype(int)
    y["om"] = (y.om_class == "coarse").astype(int)
    for label, formula in (("pooled", "y ~ om + C(model)"), ("within scene", "y ~ om + C(model) + C(scene)")):
        try:
            m = logit_cluster(y, formula)
            b, (lo, hi), p = m.params["om"], m.conf_int().loc["om"], m.pvalues["om"]
            up.append(dict(outcome="LLM broad-only answer", predictor="open labels coarse only", mode=mode, adjust=label,
                           OR=np.exp(b), lo=np.exp(lo), hi=np.exp(hi), p=p, n=len(y)))
        except Exception as e:
            up.append(dict(outcome="LLM broad-only answer", predictor="open labels coarse only", mode=mode, adjust=label, OR=np.nan, note=str(e)[:60]))
UP = pd.DataFrame(up)

# Descriptive version: LLM correctness by open-metadata class
UPd = P.groupby(["mode", "om_class"]).agg(n_answers=("artist_id", "size"), artists=("artist_id", "nunique"),
                                         any3=("any_k_relevant", "mean"), names_scene=("names_scene", "mean"),
                                         abstention=("answered", lambda s: 1 - s.mean())).reset_index()

# ======================= T4: popularity =======================
pop = []
for mode in "abc":
    x = P[(P["mode"] == mode) & ~P.fans_missing].copy()
    for name, ycol in (("LLM correct (any-of-3)", "any_k_relevant"), ("LLM abstains", None)):
        x["y"] = (~x.answered).astype(int) if ycol is None else x[ycol].astype(int)
        for label, formula in (("pooled", "y ~ log_fans + C(model)"), ("within scene", "y ~ log_fans + C(model) + C(scene)")):
            try:
                m = logit_cluster(x, formula)
                b, (lo, hi), p = m.params["log_fans"], m.conf_int().loc["log_fans"], m.pvalues["log_fans"]
                pop.append(dict(outcome=name, mode=mode, adjust=label, OR_per_10x_fans=np.exp(b), lo=np.exp(lo), hi=np.exp(hi), p=p,
                                n_artists=x.artist_id.nunique()))
            except Exception as e:
                pop.append(dict(outcome=name, mode=mode, adjust=label, OR_per_10x_fans=np.nan, note=str(e)[:60]))
POP = pd.DataFrame(pop)

# ======================= T5: diversity =======================
GBc = GB[GB.artist_id.isin(COMMON)].copy()
GBc["scene"] = GBc.artist_id.map(scene_of)
GBc["n"] = GBc.label.map(clean)
div = []
for sc in ORDER + ["All"]:
    g = GBc if sc == "All" else GBc[GBc.scene == sc]
    row = dict(Scene=sc, ref_distinct=g.n.nunique(), ref_tokens=len(g),
               ref_broad_share=g.n.isin(BROAD_N).mean())
    for mode in "ac":
        x = P[(P["mode"] == mode) & P.answered]
        if sc != "All":
            x = x[x.scene == sc]
        toks = [clean(l) for labs in x.labels for l in labs]
        row[f"llm_{mode}_distinct_per_model"] = np.mean([len({clean(l) for labs in z.labels for l in labs}) for _, z in x.groupby("model")]) if len(x) else np.nan
        row[f"llm_{mode}_tokens_per_model"] = len(toks) / 4
        row[f"llm_{mode}_broad_share"] = np.mean([t in BROAD_N for t in toks]) if toks else np.nan
    div.append(row)
DIV = pd.DataFrame(div)
# Convergence between models: mean pairwise Jaccard of label sets per artist (both models answered)
conv = []
for mode in "ac":
    for aid, g in P[(P["mode"] == mode) & P.answered].groupby("artist_id"):
        sets = [{clean(l) for l in labs} for labs in g.labels]
        if len(sets) >= 2:
            js = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
            conv.append(dict(mode=mode, artist_id=aid, scene=scene_of[aid], jaccard=np.mean(js)))
CONV = pd.DataFrame(conv).groupby(["mode", "scene"]).jaccard.mean().unstack(0)

# ======================= Robustness: RQ1 without parent genres in the broad list ==================
L2c = L2[L2.artist_id.isin(E2.index[E2.gold_a & (E2.status == "labelled")])].copy()
L2c["n"] = L2c.label.map(clean)
GBr = GB.copy(); GBr["n"] = GBr.label.map(clean)
gold_specific_strict = GBr[~GBr.n.isin(BROAD_N)].groupby("artist_id").n.apply(set)
gold_specific_loose = GBr[~GBr.n.isin(BROAD_N - PARENTS)].groupby("artist_id").n.apply(set)
rob = []
for sc_long, sc in SHORT.items():
    ids = E2.index[(E2.case == sc_long) & E2.gold_a & (E2.status == "labelled")]
    def share(gold, broad):
        k = 0
        for a in ids:
            labs = set(L2c[(L2c.artist_id == a) & (L2c.source != "deezer_album_genre")].n) - broad
            k += bool(labs & gold.get(a, set()))
        return k, len(ids)
    k1, n = share(gold_specific_strict, BROAD_N)
    k2, _ = share(gold_specific_loose, BROAD_N - PARENTS)
    rob.append(dict(Scene=sc, n=n, string_match_strict=k1, string_match_without_parents=k2,
                    repo_relevant=int(E2.loc[ids, "has_relevant_label"].sum())))
ROB = pd.DataFrame(rob).set_index("Scene").loc[ORDER].reset_index()

# ======================= Reference provenance check =======================
GE = pd.read_csv(REPO / "data/interim/goldA_evidence.csv")
gold_urls = set()
for u in GB.evidence_urls.dropna():
    gold_urls |= set(u.split())
ev_urls = set(EV.url.dropna())
ret = pd.read_csv(REPO / "results/E4c/retrieved.csv")
prov = dict(
    reference_rows=len(GB), reference_artists=GB.artist_id.nunique(),
    reference_annotators=sorted({x for a in GB.annotator for x in a.split("|")}),
    reference_cited_urls=len(gold_urls),
    rq3_passage_urls=len(ev_urls), identical_urls_between_reference_and_rq3=len(gold_urls & ev_urls),
    common_artists=len(COMMON), common_artists_with_flagged_passage=len(set(COMMON) & flagged),
    rebuilt_vs_repo_answered_agreement=round(agree, 4))
domain = lambda u: re.sub(r"^www\.", "", re.sub(r"^https?://", "", u).split("/")[0])
EVc = EV[EV.artist_id.isin(COMMON)]
dom_counts = EVc.url.dropna().map(domain).value_counts()
prov["rq3_passages_top_domains"] = dom_counts.head(12).to_dict()

# ---------- write ----------
for name, df in dict(T1_scene_named=T1, T1_scene_named_by_model=T1m.reset_index(), T2_bias_by_scene=T2,
                     T2_bias_by_model=T2m, T2b_flattening_under_evidence=FL, T2b_by_model=FLm.reset_index(),
                     T3_upstream_models=UP, T3_upstream_descriptive=UPd, T4_popularity=POP, T5_diversity=DIV,
                     T5_convergence=CONV.reset_index(), R1_broadlist_robustness=ROB).items():
    df.to_csv(OUT / f"{name}.csv", index=False)
P.assign(labels=P.labels.map(lambda l: " | ".join(l))).to_csv(OUT / "per_artist_model_mode.csv", index=False)
json.dump(dict(prov, evidence_names_scene_rate=ev_rate.round(3).to_dict()), open(OUT / "provenance.json", "w"), indent=1, ensure_ascii=False)
print("rebuilt/repo agreement on answered:", agree)
print(json.dumps(prov, indent=1, ensure_ascii=False)[:1500])

# ======================= Extra checks =======================
ex = []
for mode in "abc":
    x = P[(P["mode"] == mode)].copy()
    x["y"] = x.any_k_relevant.astype(int); x["om"] = x.om_relevant.astype(int)
    xp = x[~x.fans_missing]
    for label, df, formula in (("within scene + popularity", xp, "y ~ om + log_fans + C(model) + C(scene)"),
                               ("within scene, same artists, no popularity", xp, "y ~ om + C(model) + C(scene)")):
        m = logit_cluster(df, formula)
        ex.append(dict(check=label, outcome="LLM correct (any-of-3)", predictor="open label correct", mode=mode,
                       OR=np.exp(m.params["om"]), lo=np.exp(m.conf_int().loc["om"][0]), hi=np.exp(m.conf_int().loc["om"][1]),
                       p=m.pvalues["om"], n_artists=df.artist_id.nunique()))
    # reference-free version: open metadata names the scene -> LLM names the scene (scenes with variation only)
    z = x[x.scene.isin(["Amapiano", "Neoperreo", "Asian Underground"])].copy()
    z["y"] = z.names_scene.astype(int); z["om"] = z.om_names_scene.astype(int)
    zp = z[~z.fans_missing]
    for label, df, formula in (("alias target, within scene", z, "y ~ om + C(model) + C(scene)"),
                               ("alias target, within scene + popularity", zp, "y ~ om + log_fans + C(model) + C(scene)")):
        m = logit_cluster(df, formula)
        ex.append(dict(check=label, outcome="LLM names the scene", predictor="open metadata names the scene", mode=mode,
                       OR=np.exp(m.params["om"]), lo=np.exp(m.conf_int().loc["om"][0]), hi=np.exp(m.conf_int().loc["om"][1]),
                       p=m.pvalues["om"], n_artists=df.artist_id.nunique()))
EX = pd.DataFrame(ex); EX.to_csv(OUT / "T3b_upstream_checks.csv", index=False)

# What do models say when they answer but do not name the scene?
om = []
for mode in "abc":
    for sc in ORDER + ["All"]:
        x = P[(P["mode"] == mode) & P.answered]
        if sc != "All": x = x[x.scene == sc]
        miss = x[~x.names_scene]
        om.append(dict(mode=mode, Scene=sc, answers=len(x), scene_omitted=len(miss) / len(x) if len(x) else np.nan,
                       of_which_broad_only=miss.broad_only.mean() if len(miss) else np.nan,
                       of_which_any_broad=miss.any_broad.mean() if len(miss) else np.nan,
                       of_which_correct_other_specific=miss.any_k_relevant.mean() if len(miss) else np.nan))
OMIT = pd.DataFrame(om); OMIT.to_csv(OUT / "T2c_scene_omitted.csv", index=False)

# Broad list: how many "coarse only" artists become non-coarse if parent genres are not broad?
cc = []
for sc_long, sc in SHORT.items():
    ids = E2.index[(E2.case == sc_long) & E2.gold_a & (E2.status == "labelled") & (E2.failure_class == "coarse")]
    k = 0
    for a in ids:
        labs = set(L2c[(L2c.artist_id == a) & (L2c.source != "deezer_album_genre")].n)
        k += bool(labs & PARENTS)
    cc.append(dict(Scene=sc, coarse_only=len(ids), coarse_only_with_parent_label=k))
pd.DataFrame(cc).to_csv(OUT / "R1b_coarse_with_parent.csv", index=False)
print(EX.to_string()); print(OMIT.to_string()); print(pd.DataFrame(cc).to_string())
