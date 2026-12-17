"""Gold-B validation (reviewer point 1). Self-contained; cache and existing outputs only, no LLM calls."""
import difflib
import itertools
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "gold_b_audit"
WIKIDATA = "https://www.wikidata.org/w/api.php"
PANEL = ["deepseek/deepseek-v4-pro", "qwen/qwen4-max", "x-ai/grok-4.7"]
GENRE = {"Q188451", "Q2088357", "Q1792379", "Q24262588", "Q115484611", "Q6497510"}
TYPES = {
    "collective/label/org": {"Q215380", "Q5741069", "Q43229", "Q4830453", "Q18127", "Q2088357x", "Q891723", "Q783794",
                             "Q1194951", "Q2133344", "Q105543609", "Q9212979", "Q14350", "Q1366722"},
    "event": {"Q868557", "Q132241", "Q1656682", "Q27968055", "Q15275719", "Q1190554", "Q2761147", "Q182832", "Q11483816",
              "Q1137809"},
    "person": {"Q5"},
    "place": {"Q515", "Q6256", "Q1549591", "Q5119", "Q3624078", "Q486972", "Q82794", "Q35657", "Q1637706", "Q200250"},
    "scene/movement": {"Q968159", "Q49773", "Q2198291", "Q1047113", "Q2602337", "Q1063239"},
}
CUES = [("event", r"\b(festival|fest|party|parties|night|nights|rave series|boiler room|showcase|tour)\b"),
        ("collective/label/org", r"\b(records|recordings|label|collective|crew|sound ?system|radio|club)\b"),
        ("scene/movement", r"\b(scene|movement|underground|wave|community)\b")]
SEED = 0


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‐-―_\-/]", " ", s)
    s = re.sub(r"[^\w\s&]", "", s)
    s = re.sub(r"\bmusic\b$", "", s.strip())
    return " ".join(s.split())


def parse_json(text):
    dec, found, i = json.JSONDecoder(), None, 0
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    while (i := text.find("{", i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, i)
            found = obj if isinstance(obj, dict) else found
        except json.JSONDecodeError:
            i += 1
    return found


def cached(db, params):
    k = json.dumps([WIKIDATA, params, None], sort_keys=True, ensure_ascii=False)
    row = db.execute("select status, body from r where k=?", (k,)).fetchone()
    return json.loads(row[1]) if row and row[0] == 200 else None


def concept_type(db, label):
    hits = (cached(db, {"action": "wbsearchentities", "format": "json", "language": "en", "type": "item", "limit": 7,
                        "search": label}) or {}).get("search", [])
    qtype, qid = None, None
    if hits:
        ents = (cached(db, {"action": "wbgetentities", "format": "json", "ids": "|".join(h["id"] for h in hits),
                            "props": "claims|labels", "languages": "en"}) or {}).get("entities", {})
        exact = [h for h in hits if norm(h.get("label", "")) == norm(label) or
                 any(norm(a) == norm(label) for a in h.get("aliases", []))] or hits[:1]
        h = exact[0]
        cl = ents.get(h["id"], {}).get("claims", {})
        p31 = {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in cl.get("P31", [])}
        p279 = {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in cl.get("P279", [])}
        if (p31 | p279) & GENRE:
            qtype, qid = "genre", h["id"]
        else:
            for t, cls in TYPES.items():
                if p31 & cls:
                    qtype, qid = t, h["id"]
                    break
    n = norm(label)
    for t, rx in CUES:
        if re.search(rx, n):
            return t, qid, "cue"
    if qtype:
        return qtype, qid, "wikidata"
    return "genre (unmapped)", None, "default"


def variant(a, b, qa, qb):
    if qa and qa == qb:
        return True
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return True
    ta, tb = set(na.split()), set(nb.split())
    if len(ta | tb) and len(ta & tb) / len(ta | tb) >= 0.5:
        return True
    return difflib.SequenceMatcher(None, na.replace(" ", ""), nb.replace(" ", "")).ratio() >= 0.85


def fleiss(M):
    M = np.asarray(M, float)
    n, r = M.shape
    p1 = M.sum() / (n * r)
    pe = p1 ** 2 + (1 - p1) ** 2
    y = M.sum(1)
    po = ((y * (y - 1) + (r - y) * (r - y - 1)) / (r * (r - 1))).mean()
    return (po - pe) / (1 - pe)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ROOT / "enrichment" / "cache.sqlite", timeout=120)
    A = pd.read_csv(ROOT / "data" / "artists.csv").set_index("artist_id")
    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    LM = pd.read_csv(ROOT / "results" / "gold_b" / "label_map.csv").set_index("label")
    ST = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id")

    recs = []
    for l in open(ROOT / "results" / "gold_b" / "raw_outputs.jsonl", encoding="utf-8"):
        d = json.loads(l)
        p = parse_json(d["content"])
        for lab in (p or {}).get("labels", []) if isinstance(p, dict) else []:
            if isinstance(lab, dict) and str(lab.get("label", "")).strip():
                recs.append(dict(artist_id=d["artist_id"], model=d["model"], run=d["run"], label=str(lab["label"]).strip(),
                                 level=lab.get("level")))
    R = pd.DataFrame(recs)
    R["qid"] = R.label.map(lambda x: LM.qid.get(x) if x in LM.index and isinstance(LM.qid.get(x), str) else None)
    R["unit"] = [q if q else "str:" + norm(l) for q, l in zip(R.qid, R.label)]

    cnt = R.drop_duplicates(["artist_id", "model", "run", "unit"]).groupby(["artist_id", "model", "unit"]).run.nunique()
    ms = cnt[cnt >= 2].reset_index()
    gold_units = {(a, (o if isinstance(o, str) else "str:" + norm(l))) for a, o, l in zip(GB.artist_id, GB.ontology_id, GB.label)}

    types = {}
    for lab in R.label.unique():
        types[lab] = concept_type(db, lab)
    R["type"] = R.label.map(lambda x: types[x][0])
    R["type_source"] = R.label.map(lambda x: types[x][2])
    U = R.groupby(["artist_id", "unit"]).agg(label=("label", lambda s: s.mode().iloc[0]), type=("type", lambda s: s.mode().iloc[0]),
                                            qid=("qid", "first"), models_any=("model", "nunique")).reset_index()
    U["models_majority"] = [len(ms[(ms.artist_id == a) & (ms.unit == u)]) for a, u in zip(U.artist_id, U.unit)]
    U["accepted"] = [(a, u) in gold_units for a, u in zip(U.artist_id, U.unit)]
    U["case"] = U.artist_id.map(A.case)
    U["gold_a"] = U.artist_id.map(A.gold_a)

    cls = []
    for _, r in U[~U.accepted].iterrows():
        others = U[(U.artist_id == r.artist_id) & (U.unit != r.unit)]
        acc = others[others.accepted]
        if any(variant(r.label, o.label, r.qid, o.qid) for o in acc.itertuples()):
            c = "wording variant of an accepted label"
        elif any(variant(r.label, o.label, r.qid, o.qid) for o in others[~others.accepted].itertuples()):
            c = "wording variant of another rejected label (no consensus on wording)"
        else:
            c = "distinct concept"
        cls.append(c)
    U.loc[~U.accepted, "rejection_kind"] = cls
    U.to_csv(OUT / "proposed_units.csv", index=False, encoding="utf-8")

    tt = U[U.gold_a].groupby(["case", "type", "accepted"]).size().unstack(fill_value=0).rename(columns={True: "accepted", False: "rejected"}).reset_index()
    tt.to_csv(OUT / "types_by_case.csv", index=False)
    rk = U[U.gold_a & ~U.accepted].groupby(["case", "rejection_kind"]).size().unstack(fill_value=0).reset_index()
    rk.to_csv(OUT / "rejection_kinds_by_case.csv", index=False)
    rkt = U[U.gold_a & ~U.accepted].groupby(["type", "rejection_kind"]).size().unstack(fill_value=0).reset_index()
    rkt.to_csv(OUT / "rejection_kinds_by_type.csv", index=False)
    print(tt.to_string(index=False)); print(rk.to_string(index=False)); print(rkt.to_string(index=False))

    R["cluster"] = R.unit
    for aid, g in R.groupby("artist_id"):
        labs = g.drop_duplicates("unit")[["unit", "label", "qid"]].to_dict("records")
        parent = {x["unit"]: x["unit"] for x in labs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x, y in itertools.combinations(labs, 2):
            if variant(x["label"], y["label"], x["qid"], y["qid"]):
                parent[find(x["unit"])] = find(y["unit"])
        R.loc[g.index, "cluster"] = g.unit.map(lambda u: find(u))
    rows = {}
    for key in ("unit", "cluster"):
        c2 = R.drop_duplicates(["artist_id", "model", "run", key]).groupby(["artist_id", "model", key]).run.nunique()
        m2 = c2[c2 >= 2].reset_index()
        items, acc = [], Counter()
        for (aid, u), g in R.groupby(["artist_id", key]):
            who = set(m2[(m2.artist_id == aid) & (m2[key] == u)].model)
            items.append([int(m in who) for m in PANEL])
            if len(who) >= 2:
                acc[aid] += 1
        lab_art = set(acc)
        rows[key] = dict(units="frozen (QID / normalised string)" if key == "unit" else "wording variants merged (exploratory)",
                         items=len(items), fleiss_kappa=fleiss(items), labels_with_2of3=sum(acc.values()),
                         **{f"uncertain_{A.case[a] if False else ''}": None for a in []})
        for case in A.case.unique():
            ids = A[(A.case == case) & A.gold_a].index
            rows[key][f"gold-A labelled: {case.split(' ')[0]}"] = f"{sum(a in lab_art for a in ids)}/{len(ids)}"
    K = pd.DataFrame(rows.values())
    K.to_csv(OUT / "kappa_merged_sensitivity.csv", index=False)
    print(K.to_string(index=False))

    ky = ST[(ST.status == "uncertain") & ST.gold_a & ST.case.str.startswith("Kyiv")].index
    rows = []
    for aid in ky:
        g = R[R.artist_id == aid]
        for m in PANEL:
            gm = g[g.model == m]
            maj = gm.groupby("unit").run.nunique()
            labs = gm.drop_duplicates("unit").set_index("unit")
            rows.append(dict(artist_id=aid, name=A.loc[aid, "name"], model=m.split("/")[1],
                             labels_majority="; ".join(f"{labs.loc[u, 'label']} [{labs.loc[u, 'type']}]" for u in maj[maj >= 2].index) or "(none)",
                             labels_any_run="; ".join(sorted(set(gm.label))) or "(none)"))
    pd.DataFrame(rows).to_csv(OUT / "kyiv_uncertain_detail.csv", index=False, encoding="utf-8")

    rng = np.random.default_rng(SEED)
    pick = []
    for case in sorted(A.case.unique()):
        lab = ST[(ST.case == case) & ST.gold_a & (ST.status == "labelled")].index.tolist()
        pick += list(rng.choice(lab, min(6, len(lab)), replace=False))
    unc = ST[ST.gold_a & (ST.status == "uncertain")]
    kyu = unc[unc.case.str.startswith("Kyiv")].index.tolist()
    pick += list(rng.choice(kyu, min(10, len(kyu)), replace=False))
    oth = unc[~unc.case.str.startswith("Kyiv")].index.tolist()
    pick += list(rng.choice(oth, min(4, len(oth)), replace=False))
    ev = pd.read_csv(ROOT / "enrichment" / "goldA_evidence.csv")
    sheet = []
    for aid in pick:
        e = ev[(ev.case == A.loc[aid, "case"]) & (ev.artist == A.loc[aid, "name"])]
        sheet.append(dict(artist_id=aid, name=A.loc[aid, "name"], case=A.loc[aid, "case"], gold_b_status=ST.loc[aid, "status"],
                          gold_b_labels="; ".join(GB[GB.artist_id == aid].label),
                          panel_rejected_labels="; ".join(U[(U.artist_id == aid) & ~U.accepted].label),
                          evidence=e.evidence.iloc[0] if len(e) else "",
                          q1_labels_supported_by_evidence="", q2_missing_labels="", q3_type_of_each_label="",
                          q4_should_be_uncertain="", auditor="", minutes=""))
    pd.DataFrame(sheet).to_csv(OUT / "human_audit_sheet.csv", index=False, encoding="utf-8")
    print("audit sample:", len(pick))


if __name__ == "__main__":
    main()
