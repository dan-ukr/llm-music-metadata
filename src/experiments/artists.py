"""I4: data/artists.csv, one row per artist (187 gold-A + 91 excluded)."""
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATUS = {"confirmed_title": "confirmed", "candidate_unconfirmed": "candidate", "not_found": "not_found"}
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def itunes_artist_ids():
    db = sqlite3.connect(ROOT / "data" / "interim" / "cache.sqlite", timeout=120)
    out = {}
    for (body,) in db.execute("select body from r where k like '%itunes.apple.com%' and status=200"):
        for t in json.loads(body).get("results", []):
            if "trackId" in t and "artistId" in t:
                out.setdefault(t["trackId"], t["artistId"])
    return out


def fix_deezer_duplicates(out, G):
    """Step 0.1 rule (our decision, 22 Nov 2026): Deezer has duplicate artist pages. If a gold-A artist's matched"""
    import sys
    import unicodedata
    sys.path.insert(0, str(ROOT / "src" / "corpus"))
    from enrich import Http
    h = Http(ROOT / "data" / "interim" / "cache.sqlite")
    n = lambda s: " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", str(s)).casefold()).split())
    fans = dict(zip(zip(G.case, G.artist), G.dz_fans))
    fixes = []
    out["deezer_alt_id"] = None
    for i, a in out[out.gold_a & out.deezer_id.notna()].iterrows():
        f = fans.get((a.case, a["name"]))
        if pd.isna(f) or f >= 100:
            continue
        d = h.get("https://api.deezer.com/search/artist", {"q": a["name"], "limit": 25}) or {}
        best = max(((c["nb_fan"], c["id"]) for c in d.get("data", []) if n(c["name"]) == n(a["name"])), default=(0, None))
        if best[1] and best[1] != int(a.deezer_id) and best[0] >= 10 * max(f, 10):
            fixes.append(dict(artist_id=a.artist_id, name=a["name"], old_deezer_id=int(a.deezer_id), old_fans=int(f),
                              new_deezer_id=best[1], new_fans=best[0]))
            out.loc[i, "deezer_alt_id"] = int(a.deezer_id)
            out.loc[i, "deezer_id"] = best[1]
            albums = h.get(f"https://api.deezer.com/artist/{best[1]}/albums", {"limit": 100}) or {}
            top = h.get(f"https://api.deezer.com/artist/{best[1]}/top", {"limit": 50}) or {}
            ids = {al["id"] for al in albums.get("data", [])} | {t["album"]["id"] for t in top.get("data", []) if t.get("album")}
            for al in sorted(ids):
                h.get(f"https://api.deezer.com/album/{al}")
    pd.DataFrame(fixes, columns=["artist_id", "name", "old_deezer_id", "old_fans", "new_deezer_id", "new_fans"]) \
        .to_csv(ROOT / "data" / "deezer_fixes.csv", index=False, encoding="utf-8")
    print("Deezer duplicate-page fixes:", fixes)
    return out


def status_of(s):
    return STATUS[str(s).split(" | ")[0]] if pd.notna(s) else "not_found"


def main():
    xl = ROOT / "data" / "interim" / "corpus.xlsx"
    G = pd.read_excel(xl, sheet_name="Artists_goldA")
    X = pd.read_excel(xl, sheet_name="Artists_excluded")
    E = pd.read_excel(ROOT / "data" / "interim" / "enriched.xlsx", sheet_name="Artists")
    M = pd.read_csv(ROOT / "data" / "interim" / "deezer_tracks_manifest.csv")
    T = pd.read_csv(ROOT / "data" / "interim" / "corpus_tracks.csv")

    gid = M.drop_duplicates(["case", "artist"]).set_index(["case", "artist"]).artist_id
    track2art = itunes_artist_ids()
    it = {}
    for key, g in T[T.itunes_id.notna()].groupby(["case", "artist"]):
        votes = Counter(track2art.get(int(i)) for i in g.itunes_id if track2art.get(int(i)))
        it[key] = votes.most_common(1)[0][0] if votes else None

    def first_uuid(s):
        m = UUID.search(str(s)) if pd.notna(s) else None
        return m.group(0) if m else None

    rows = []
    for _, a in G.iterrows():
        rows.append(dict(artist_id=gid[(a.case, a.artist)], name=a.artist, case=a.case, gold_a=True,
                         mbid=a.mb_artist, mb_candidate=None if pd.notna(a.mb_artist) else first_uuid(a.mb_candidates),
                         deezer_id=a.dz_artist, itunes_id=it.get((a.case, a.artist)),
                         id_status=status_of(a.status), seed_method=a.seed_method))
    Ei = E.set_index(["case", "artist"])
    for case, g in X.groupby("case", sort=False):
        prefix = gid[gid.index.get_level_values(0) == case].iloc[0].split("-")[0]
        for n, (_, a) in enumerate(g.sort_values("artist", key=lambda s: s.str.casefold()).iterrows(), 1):
            e = Ei.loc[(case, a.artist)] if (case, a.artist) in Ei.index else pd.Series(dtype=object)
            mbid = e.get("mb_artist")
            rows.append(dict(artist_id=f"{prefix}-X{n:02d}", name=a.artist, case=case, gold_a=False,
                             mbid=mbid, mb_candidate=None if pd.notna(mbid) else first_uuid(e.get("mb_candidates")),
                             deezer_id=e.get("dz_artist"), itunes_id=None,
                             id_status=status_of(e.get("status")), seed_method=a.seed_method))

    out = pd.DataFrame(rows)
    out = fix_deezer_duplicates(out, G)
    for c in ("deezer_id", "deezer_alt_id", "itunes_id"):
        out[c] = out[c].astype("Int64")
    assert out.artist_id.is_unique and len(out) == len(G) + len(X)
    (ROOT / "data").mkdir(exist_ok=True)
    out.to_csv(ROOT / "data" / "artists.csv", index=False, encoding="utf-8")
    print(out.groupby(["gold_a", "id_status"]).size().unstack(fill_value=0))
    print("gold-A with itunes_id:", out[out.gold_a].itunes_id.notna().sum(),
          "| gold-A candidates with an MB candidate id:", out[out.gold_a].mb_candidate.notna().sum())


if __name__ == "__main__":
    main()
