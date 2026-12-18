"""Export the annotated corpus (data/corpus/*.csv) from the pipeline outputs.

Released: scenes, candidate and admitted artists with their identifiers, the sources that admit them,
the reference labels, and the track list. Not released (paper, Ethics and Data Statement): platform-derived
popularity values and genre labels (Deezer fans and genres, track ranks, ListenBrainz counts).
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "corpus"

# case names used by the pipeline -> scene names used in the paper
SCENE = {"Amapiano (control)": "Amapiano", "Neoperreo": "Neoperreo",
         "Kyiv techno/rave (Ukrainian artists only)": "Kyiv underground techno",
         "Asian Underground": "Asian Underground", "Mahraganat": "Mahraganat"}

# scene definitions (paper, Section 2 and Appendix A)
SCENES = pd.DataFrame([
    dict(scene="Amapiano", artist_id_prefix="AMA", region="South Africa", languages="Zulu, Sotho, English",
         scripts="Latin", period="2012-", scene_name="established"),
    dict(scene="Neoperreo", artist_id_prefix="NEO", region="Latin America, Spain", languages="Spanish",
         scripts="Latin", period="mid-2010s-", scene_name="contested"),
    dict(scene="Kyiv underground techno", artist_id_prefix="KYI", region="Ukraine", languages="Ukrainian",
         scripts="Cyrillic, Latin", period="2014-", scene_name="none established"),
    dict(scene="Asian Underground", artist_id_prefix="ASI", region="UK (South Asian diaspora)", languages="English",
         scripts="Latin", period="1993-2003", scene_name="contested umbrella term"),
    dict(scene="Mahraganat", artist_id_prefix="MAH", region="Egypt", languages="Egyptian Arabic",
         scripts="Arabic, Latin", period="2000s-", scene_name="established locally"),
])


def main():
    OUT.mkdir(exist_ok=True)
    SCENES.to_csv(OUT / "scenes.csv", index=False)

    A = pd.read_csv(ROOT / "data" / "artists.csv")
    ev = pd.read_csv(ROOT / "data" / "interim" / "goldA_evidence.csv")
    G = pd.read_excel(ROOT / "data" / "interim" / "corpus.xlsx", sheet_name="Artists_goldA")
    E = pd.read_excel(ROOT / "data" / "interim" / "enriched.xlsx", sheet_name="Artists")
    st = pd.read_csv(ROOT / "results" / "gold_b" / "status.csv").set_index("artist_id").status
    wd = pd.concat([G.assign(gold_a=True), E.assign(gold_a=False)]).drop_duplicates(["case", "artist", "gold_a"])
    A = A.merge(wd[["case", "artist", "gold_a", "wikidata_qid"]], left_on=["case", "name", "gold_a"],
                right_on=["case", "artist", "gold_a"], how="left").drop(columns="artist")
    A = A.merge(ev[["case", "artist", "variants", "n_keys", "keys", "evidence"]], left_on=["case", "name"],
                right_on=["case", "artist"], how="left").drop(columns="artist")
    assert len(A) == 278 and A.gold_a.sum() == 187 and A.n_keys.notna().all()
    A["scene"] = A.case.map(SCENE)
    artists = pd.DataFrame(dict(
        artist_id=A.artist_id, name=A.name, scene=A.scene, admitted=A.gold_a, name_variants=A.variants,
        n_independent_sources=A.n_keys.astype(int), source_keys=A["keys"].fillna(""), seed_method=A.seed_method,
        identity=A.id_status, musicbrainz_id=A.mbid, wikidata_qid=A.wikidata_qid,
        deezer_artist_id=A.deezer_id.astype("Int64"), itunes_artist_id=A.itunes_id.astype("Int64"),
        has_reference_labels=A.artist_id.map(st).eq("labelled")))  # otherwise the source pages name no genre
    artists.sort_values("artist_id").to_csv(OUT / "artists.csv", index=False, encoding="utf-8")

    # one row per (artist, source key, detail): "key: detail [url] || key: detail ..."
    rows = []
    for a in A.itertuples():
        for item in str(a.evidence).split(" || ") if pd.notna(a.evidence) else []:
            key, _, detail = item.partition(": ")
            url = next((t for t in detail.split() if t.startswith("http")), "")
            rows.append(dict(artist_id=a.artist_id, name=a.name, scene=a.scene, admitted=a.gold_a, source_key=key,
                             source_kind=key.split(":")[0] if ":" in key else key,
                             detail=" ".join(t for t in detail.split() if not t.startswith("http")), url=url))
    pd.DataFrame(rows).sort_values(["artist_id", "source_key"], kind="stable").to_csv(
        OUT / "sources.csv", index=False, encoding="utf-8")

    GB = pd.read_csv(ROOT / "data" / "gold_b.csv")
    who = A.set_index("artist_id")
    ref = pd.DataFrame(dict(artist_id=GB.artist_id, name=GB.artist_id.map(who.name), scene=GB.artist_id.map(who.scene),
                            label=GB.label, wikidata_qid=GB.ontology_id, level=GB.level, n_models=GB.n_models,
                            panel=GB.annotator, evidence_urls=GB.evidence_urls))
    ref.to_csv(OUT / "reference_labels.csv", index=False, encoding="utf-8")

    T = pd.read_csv(ROOT / "data" / "interim" / "corpus_tracks.csv")
    M = pd.read_csv(ROOT / "data" / "interim" / "deezer_tracks_manifest.csv")
    assert len(T) == len(M) and (T.track.astype(str) == M.title.astype(str)).all()
    tracks = pd.DataFrame(dict(
        track_id=M.track_id, artist_id=M.artist_id, scene=T.case.map(SCENE), artist=T.artist, title=T.track,
        origin=T.origin, year=T.year.astype("Int64"), musicbrainz_recording=T.mb_recording, isrc=M.isrc,
        deezer_track_id=M.deezer_track_id.astype("Int64"), itunes_track_id=T.itunes_id.astype("Int64"),
        duplicate_of=M.duplicate_of))
    tracks.to_csv(OUT / "tracks.csv", index=False, encoding="utf-8")

    print("artists:", len(artists), "admitted:", int(artists.admitted.sum()), "| sources:", len(rows),
          "| reference labels:", len(ref), "| tracks:", len(tracks), "unique:", int(tracks.duplicate_of.isna().sum()))


if __name__ == "__main__":
    main()
