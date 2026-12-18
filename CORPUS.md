# Corpus construction

Corpus-construction scripts are in `src/corpus/`; their inputs in `data/raw/` and outputs in `data/interim/`.

This document describes how we built the corpus used by every experiment: 1,750 tracks (350 per case) by 187 gold-A artists, with 91 excluded artists kept for comparison. Corpus construction is one step with six parts, from seed sources to a balanced track list with Deezer and iTunes identifiers. Parts 2–6 are scripts that read and write the shared HTTP cache, so the whole step re-runs with one command (section 11). In the paper, gold-A artists are the *admitted* artists and the excluded ones the remaining *candidates* (278 in all); the released, annotated corpus is in `data/corpus/` (`src/experiments/export_corpus.py`).

Metadata snapshot: 2 Nov 2026 (Deezer matching of all corpus tracks: 10–11 Nov 2026).

| Part | What | Code | Output |
|---|---|---|---|
| 1 | Seed collection from scene sources | (manual reading of pages) | `data/raw/seed_tracks.csv`, `data/raw/seed_sources.xlsx` |
| 2 | Metadata enrichment of the seeds | `enrich.py` | `data/interim/enriched.xlsx` |
| 3 | Gold-A review: scene membership from independent evidence | `review.py` | `data/interim/goldA_evidence.csv` |
| 4 | Track selection: all tracks of gold-A artists, balanced across cases | `tracks.py` | `data/interim/corpus.xlsx`, `data/interim/corpus_tracks.csv` |
| 5 | Deezer matching for every corpus track | `dz_retry.py` | `data/interim/deezer_retry.csv` |
| 6 | Track manifest with our artist IDs, ISRCs and Deezer IDs | `deezer_manifest.py` | `data/interim/deezer_tracks_manifest.csv` |

`describe.py` prints the descriptive statistics of the result.

---

## 0. Design constraints

These constraints from our study plan shaped every part below:
- **Seeds must be independent of platform genre tags.** Otherwise the open-metadata analysis (RQ1) would measure what the platforms already know.
- **Gold-A needs ≥2 independent sources** (label, line-up, expert or press). Gold must not rest on tags or on texts that LLMs were trained on.
- **The unit of analysis is the artist (MBID), each with several tracks.**
- **Density is a set of separate indicators**, not one index: tags and genres, MusicBrainz relations, Wikidata statements, Wikipedia languages. Deezer fans are the popularity control.
- **Failure taxonomy:** absent / colliding / coarse / untranslated.

---

## 1. Seed collection

We collected **602 candidate tracks** by reading scene sources: release and compilation tracklists, NTS radio shows, curated playlists and press lists. Every seed row carries a `source_id` and `source_url`, and its title appears on that page. No platform tag search was used to form seeds. The seeds are a candidate pool, not gold: scene membership is decided only in part 3.

| Case | Seed tracks | Artists (first credited name) |
|---|---|---|
| Kyiv underground techno (Ukrainian artists only) | 115 | 47 |
| Amapiano (control) | 153 | 77 |
| Neoperreo | 146 | 74 |
| Mahraganat | 84 | 46 |
| Asian Underground | 104 | 54 |

Rules applied while collecting (`seed_sources.xlsx`, sheet `README`):
- **Kyiv underground techno.** The scene has no genre tag and no established name, so its candidates come from the scene's own channels rather than from metadata: tracks played on the Cxema radio show on NTS (10 episodes, 2019–2026: 62 tracks) and tracks released on Kyiv labels and compilations (Standard Deviation, Pure Tool, Mystictrax, NECHTO; *Together for Ukraine*, *From Ukraine, For Ukraine*, *BITE Shedding Skin*: 53 tracks). Ukrainian artists only: we kept an artist when a source states their Ukrainian or Kyiv-scene status (tier A) or when they host the Cxema show (tier B). In parallel, we checked the candidates by hand against the line-ups that Cxema and similar Kyiv events announce on their Telegram channels, and rejected the artists that did not match; this hand check is not stored in the files. The 79 other tracks, mostly international guests on compilations, are on sheet `Kyiv_excluded`. This gives 47 candidates; like all candidates, they entered the corpus only with two independent sources (34 admitted).
- **Asian Underground.** A `tier` column separates the mainstream names (Talvin Singh, Nitin Sawhney, Asian Dub Foundation, Cornershop, Panjabi MC, Apache Indian, Jay Sean, M.I.A., A.R. Rahman) from niche acts. We define the scene through its institutions (Anokha, Outcaste, Swaraj, Bombay Jungle; labels Outcaste, Nation, Omni, Nasha), because the term is a contested umbrella rather than a sound.
- **Year.** `year_basis` separates the release year from the year of the list, mix or broadcast in which a track was found. Only `release` years are used as release years.
- **Line-ups.** Sheet `Cxema_lineups_UA` lists the line-ups of 13 Cxema and Cxema-related events (2018–2026, from press, Resident Advisor and Boiler Room pages), with performers split into confirmed Ukrainians and others; `Lineups_evidence` holds other Kyiv events and festivals. Line-ups are evidence for admission (section 6.2), not a source of candidates: 20 of the 47 Kyiv candidates appear in them.
- **Rejected source types.** A "desi hip-hop" query returned Indian and Tamil communities rather than the British scene, so it was dropped. Reddit (229 scraped posts, no comments) served only as vocabulary and weak confirmation, never as gold, and its text is not redistributed.
- **Tag-seeded artists** (found through MusicBrainz tag searches such as `tag:neoperreo`) form a separate group (`seed_method = mb_tag`). They pass through the same gold-A rule and are reported separately from independently seeded artists, because an artist found through a tag has that tag by construction.

---

## 2. Pilot probe

Before building the pipeline we queried the top 4 artists of each case (20 rows) against MusicBrainz, Deezer and ListenBrainz, then Arabic-script names and scene labels. The pilot changed the design more than any later step.

| Finding | Example | Consequence |
|---|---|---|
| A search score of 100 can point to the wrong artist | "Sadat" → Sadat X (US rapper), score 100. "عصام صاصا" → a different عصام, score 100. Deezer "Pogulyay" → Pulyay | Name search alone is not a match. A match needs **track evidence** |
| Matching errors pile up in sparse cases | Mahraganat by Latin name: 0 of 4 correct | Errors would imitate the effect we measure (low density, low popularity), so they are a validity threat, not just noise |
| Script matters | حمو بيكا and حسن شاكوش are in MusicBrainz, "Hamo Bika" is not | "Untranslated" already happens when matching artists, before any genre label comes in |
| Temporary failures look like absence | DJ Maphorisa missing on the first run, found on the second | Retries plus a cache; "absent" only after a successful lookup |
| "Rich" depends on the source | Kabza De Small: 227k Deezer fans, 409 ListenBrainz users, **0** similar artists | Density must be reported per source |
| Scene labels exist as MusicBrainz entities | Outcaste 53 releases, Nation 79, Terror Negro 5, 100Copies 7, Standard Deviation 8. Bheja Fry, Muscut, Cxema absent | Label catalogues are a tag-independent source of evidence |
| The primary-artist split is lossy | "Tomasa del Real" / "Tomasa Del Real" | Normalise names before counting artists |

---

## 3. Decisions fixed before any experiment

1. **ListenBrainz similar artists** are collected under a fixed algorithm string (`Run_meta` of `enriched.xlsx`); the paper does not use them.
2. **Tag-seeded artists form a separate stratum** (section 1).
3. **No paid or keyed APIs** for the corpus. Last.fm and authenticated Discogs are not used; Discogs only through its public endpoints.
4. **Asian Underground** was planned with a historical (1993–2003) and a contemporary sub-case. 91 of the 92 dated seed rows are from 2003 or earlier, and the contemporary pool was never collected, so the case is historical only.
5. **Matching rule:**
   - an artist ID needs track evidence: the title matches and the artist name matches, or the Deezer ISRC resolves in MusicBrainz;
   - "not in MusicBrainz" and "not matched" are recorded as different values;
   - the data is a dated snapshot;
   - we did not edit MusicBrainz or Wikidata during the measurement.

---

## 4. Architecture

| File | Role |
|---|---|
| `enrich.py` | Seed tracks → MusicBrainz / Deezer / iTunes / Wikidata / ListenBrainz metadata. Writes `data/interim/enriched.xlsx` |
| `review.py` | Gold-A evidence per artist; merges identities. Writes `data/interim/goldA_evidence.csv` |
| `data/raw/goldA_manual_evidence.csv` | 92 web press findings (case, artist, key, URL) added by hand |
| `tracks.py` | Builds the balanced track corpus. Writes `corpus.xlsx` and `corpus_tracks.csv` |
| `dz_retry.py` | Deezer matching for corpus tracks without a Deezer ID. Writes `data/interim/deezer_retry.csv` |
| `deezer_manifest.py` | Track manifest (IDs, ISRC, our artist IDs); marks duplicate recordings |
| `describe.py` | Prints the descriptive statistics |
| `data/interim/cache.sqlite` | Every HTTP response (URL + params → body + timestamp). This is the snapshot, and it makes re-runs resumable and deterministic |
| `logs/corpus/*.log` | Run logs, including the rejected iterations of part 4 |

**Engineering choices:**
- **Rate limits per host:** MusicBrainz 1.05 s, Deezer 0.12 s, iTunes 3.1 s, Discogs 2.6 s, Wikidata/Wikipedia 0.2 s.
- **Retries with backoff** on 403/429/5xx and on Deezer's in-body quota error.
- **Failed requests are not cached**, so a re-run retries them. They are listed in `failed_requests.txt` and counted in `Run_meta`.
- **One normalisation function** (NFKC, casefold, brackets and "feat." stripped) and **one similarity function** (difflib ratio; a substring counts as 0.9 if the shorter string has ≥4 characters). Thresholds: names ≥0.85, titles ≥0.80.
- **Every judgment call is in code or in a CSV.**

---

## 5. Metadata enrichment (`enrich.py`)

**Per track:**
1. MusicBrainz recording search `recording:"title" AND artist:"primary"`. The match is accepted only if the title similarity and an artist-credit similarity both pass.
2. Deezer search `artist:"…" track:"…"`, then a free-text search; then `/track/{id}` for ISRC and preview.
3. If MusicBrainz failed and Deezer gave an ISRC: MusicBrainz `/isrc/{isrc}`. This bridges scripts, e.g. a Latin-letter Deezer entry to an Arabic MusicBrainz entry.
4. iTunes search, where Deezer had no preview.

**Per artist:**
- Status: `confirmed_title` or `confirmed_isrc`; `candidate_unconfirmed` (a MusicBrainz artist with the same name exists, but there is no track evidence); `not_found`.
- MusicBrainz lookup with aliases, tags, genres and URL/artist/label/event relations.
- Wikidata (statements, Wikipedia sitelinks, genre statements with the number of label languages).
- Deezer artist (fans). Fallback, used only if no track matched on Deezer: a same-name Deezer artist whose top tracks share ≥2 titles with the artist's MusicBrainz recordings.
- ListenBrainz popularity, and similar artists under the fixed algorithm string.

**Defects found by checking results, and fixed:**
- **11 temporary MusicBrainz failures** in the first full run. Re-run from the cache: 0 failures.
- **Co-credit attribution.** Omar Kamal had been given Hassan Shakosh's Deezer page (318k fans) through a joint track. Fix: artist IDs come only from the credit that matches the *primary* artist; a co-credit match keeps the recording but not the artist ID. The same rule applies to ISRC: a cross-script name mismatch becomes a review candidate, not an ID.
- **Talvin Singh had no Deezer fans** because none of his seed tracks matched. This prompted the artist-level fallback above.

**Results** (290 normalised artists):

| Case | Matched (track evidence) | Candidate only | Not found |
|---|---|---|---|
| Amapiano | 33 | 34 | 9 |
| Asian Underground | 46 | 2 | 4 |
| Kyiv | 25 | 17 | 5 |
| Mahraganat | 4 | 14 | 27 |
| Neoperreo | 31 | 28 | 11 |

Seed tracks matched: 289/602 in MusicBrainz (285 by title, 4 by ISRC) and 339/602 on Deezer.

---

## 6. Gold-A review (`review.py` + web evidence)

**Rule:** an artist enters the corpus if ≥2 independent sources connect them to the scene.

### 6.1 What "independent" means

We operationalised independence as *different institution or publisher*. Several reports of one underlying fact collapse into one **key**:
- **Cxema.** Its line-ups, its NTS show and press about Cxema events → one key, `Cxema`.
- **Neoperreo collective.** Its parties and its NTS radio show → one key.
- **Labels.** A release on label X, whether found in MusicBrainz, Discogs, Deezer or the label's own compilation → `label:X`. MusicBrainz and Discogs are not independent of each other, because MusicBrainz often imports from Discogs.
- **Publishers.** Music In Africa's four yearly lists → one key. Wikipedia in any language, plus its mirrors → `Wikipedia`.
- **Syndication** collapsed: IOL titles (The Post, The Mercury, Sunday Tribune, Pretoria News) → `press:IOL`; Hypebot = Chartmetric (same article); CairoScene / SceneNow / SceneNoise → `press:CairoScene`.

**Not evidence:**
- MusicBrainz tags and Wikidata genre statements (gold must be independent of labels).
- Reddit (weak by the seed rule).
- Tag-seeded sources N15 and U06.
- The artist's own pages and albums (N02, N03, N06, U02–U04, A01, A02).
- Playlists or events not tied to the scene: Serato "Savanna Dry 2", Audiomack "wegz", SceneNoise "Zee3", Motherland, Red Bull Unlocked, Vibras Fest.

Each of the 67 seed sources is mapped to a key by hand (`SOURCE_KEY` in `review.py`), and so is each line-up event (`LINEUP_KEY`).

### 6.2 Automated evidence

1. **Seed sources** whose track credits name the artist (word-boundary match on normalised strings).
2. **Line-up sheets** (`Lineups_evidence`, `Cxema_lineups_UA`).
3. **Releases on scene labels.** The scene labels per case were fixed from the seed sources and the vocabulary, *not* from tags. Release lists come from MusicBrainz (`artist` and `track_artist` browse, so compilation appearances count), Discogs artist releases (via the MusicBrainz URL link) and Deezer album labels.
4. **Wikipedia.** The artist's own article in the relevant languages, checked for case keywords; then full-text Wikipedia search for any page naming both the artist and the scene.

Artists with ≥2 keys: **100** after steps 1–3, **138** after the Wikipedia search.

### 6.3 Identity repair

The one-key list showed that the first-credited-name split of the seeds had broken identities, so we merged them (`ALIASES`):
- **Same act, several spellings or scripts:** El Madfaagya / El Madfaageya / Madf3gya; الدخلاوية / El Dakhlaweya; Figo / DJ Figo; Oka W Ortega / Oka W Ortega W Shehta; T.J. Rehmi / TJ Rehmi; Team Amr Haha / Amr Haha.
- **Alias:** Mahatma T = Talvin Singh (found during the web search).
- **Remix credited to the original artist** where the scene artist is the remixer: Craig David (Rishi Rich remix) → Rishi Rich; Trilok Gurtu (T.J. Rehmi remix) → TJ Rehmi; two Juttla mixes → Juttla.

### 6.4 Web press search

For artists still one key short we ran one web search each, about 120 artists, using `"artist" + scene term`. A hit counted only if it was a press, editorial, festival or label page from a publisher not already counted. Streaming and aggregator pages (Shazam, Apple Music, Viberate, Chartmetric profiles, Mixgraph, Beatport) never counted.

For neoperreo we switched to a systematic check: we fetched ten genre-defining articles (Wikipedia, Boiler Room, MIDiA, Latinolife, The FADER, Bandcamp Daily, Remezcla, Hypebot/Chartmetric, INTO) and listed which corpus artists each names, with context, for acceptance. This found the Hypebot/Chartmetric duplicate and confirmed Jamez Manuel, Arca and MC Buzz.

### 6.5 Results

| Case | Artists (after merges) | Gold-A | Pass rate | Excluded: 0 keys / 1 key |
|---|---|---|---|---|
| Amapiano | 76 | 68 | 89% | 6 / 2 |
| Asian Underground | 46 | 30 | 65% | 0 / 16 |
| Kyiv | 47 | 34 | 72% | 0 / 13 |
| Mahraganat | 39 | 19 | 49% | 4 / 16 |
| Neoperreo | 70 | 36 | 51% | 5 / 29 |

Of the 8 tag-seeded artists, 2 passed (Rosa Perreo, and one in Asian Underground). They remain a separate stratum.

**Evidence mix among gold-A artists** (key occurrences by kind):

| Case | press | Wikipedia | label | comp | scene institution | dj / editorial | event / film |
|---|---|---|---|---|---|---|---|
| Amapiano | 128 | 46 | 0 | 0 | 0 | 0 | 2 |
| Asian Underground | 1 | 22 | 34 | 11 | 15 (Anokha, Swaraj) | 0 | 0 |
| Kyiv | 8 | 2 | 44 | 21 | 21 (Cxema, Strichka) | 0 | 3 |
| Mahraganat | 21 | 17 | 5 | 0 | 0 | 11 | 6 |
| Neoperreo | 34 | 27 | 3 | 0 | 17 (collective) | 21 | 0 |

Amapiano is documented by **press**; Kyiv and Asian Underground by **institutions** (labels, compilations, club nights); Neoperreo by **press plus its own collective**; Mahraganat by a thin mix. The kind of documentation differs between scenes, not just its amount.

---

## 7. Track selection (`tracks.py`)

Two requirements: no fixed cap per artist (an artist who represents the scene and has more tracks contributes more), and cases of equal size, for comparability.

### 7.1 Design

1. **Pool per gold-A artist:** seed tracks (always kept, because a source grounds them); Deezer top tracks with a preview; iTunes songs (lower priority). Versions and remixes of one title collapse to one track.
2. **Representativeness gate.** Only a representative artist gets tracks beyond the seeds, i.e. one with at least one of: ≥3 keys; artist-level evidence (press, film, event, scene line-up or collective); a listing in the scene's own Wikipedia article; an own Wikipedia article naming the scene in strict terms ("Asian Underground/Asian Massive", "amapiano", "neoperreo", "mahraganat/electro-shaabi/مهرجانات", "Cxema/Kyiv techno"). Sixteen gold-A artists who appear only on compilations keep just their seed tracks: 11 in Asian Underground (e.g. 4 Hero, Swami), 2 in Kyiv, 2 in Mahraganat, 1 in Neoperreo.
3. **Scene period for added tracks:** Asian Underground 1993–2003, Kyiv ≥2013, amapiano ≥2012, neoperreo ≥2014, mahraganat ≥2005. Year source: the MusicBrainz first-release date, by recording title first and then by release-group title. Deezer's date is a fallback only, because it dates albums by their digital (re)release. Seed tracks dated only by a list or broadcast get MusicBrainz or Deezer release years.
4. **iTunes vetting.** iTunes merges same-name artists into one page. For MusicBrainz-matched artists a song is accepted only if its title is one of their MusicBrainz recordings; otherwise the iTunes artist must share ≥2 titles with the artist's known tracks.
5. **Balancing.** Each case is filled one track per artist per pass, in priority order (seed → Deezer popularity → iTunes). The target is the smallest pool, i.e. the size every case can reach.
6. **iTunes preview check for every selected track:** the artist's iTunes catalogue is matched by title first; for the rest, one direct search each.

### 7.2 Iterations (logged in `logs/corpus/tracks*.log`)

| Run | Change | Pools (Kyiv / Amapiano / Neoperreo / Mahraganat / AU) | Target | Verdict |
|---|---|---|---|---|
| 1 | Deezer top + iTunes only where Deezer had no artist; Deezer years | 658 / 480 / 533 / 229 / **124** | 124 | **Rejected.** Smaller than the seed set: remaster dates pushed 1990s AU tracks out of the period |
| 2 | MusicBrainz original years | 658 / 480 / 525 / 229 / 152 | 152 | **Rejected.** AU still binding, and too small |
| 3 | iTunes for all artists | 1046 / 3008 / 1140 / 935 / 532 | 532 | **Rejected.** "Joi" got choral tracks (iTunes artist merge); 4 Hero contributed 57 drum & bass tracks to AU |
| 4 | Representativeness gate + iTunes vetting | 421 / 2085 / 898 / 593 / 313 | 313 | Close, but manual Wikipedia evidence and genre-article listings were not parsed, and Ma3azef was mislabelled as press |
| 5 | Fixed Wikipedia parsing; Ma3azef NTS show reclassified as DJ evidence; Figo / Dakhlaweya / Amr Haha merges | 421 / 2085 / 927 / 593 / **350** | **350** | **Accepted** |
| 6 | Tracks taken from iTunes labelled `not checked` on Deezer instead of "not on Deezer" | same | 350 | Final |

Each rejected version looked plausible from its top-level counts. The defects appeared only when we inspected samples (which tracks, which artists, which years).

### 7.3 Result

`origin` in `corpus_tracks.csv` is `seed:<source_id>`, `deezer_top` or `itunes_artist`.

| Case | Artists | Tracks | Seed / Deezer top / iTunes | Any preview | Deezer preview | iTunes preview | Years (min · median · max) | Top-3 artist share |
|---|---|---|---|---|---|---|---|---|
| Amapiano | 68 | 350 | 116 / 183 / 51 | 344 | 290 | 289 | 2014 · 2023 · 2026 | 6% |
| Asian Underground | 30 | 350 | 85 / 61 / 204 | 331 | 122 | 320 | 1993 · 1999 · 2017 | 42% |
| Kyiv | 34 | 350 | 90 / 11 / 249 | 310 | 28 | 308 | 2013 · 2022 · 2026 | 34% |
| Mahraganat | 19 | 350 | 59 / 27 / 264 | 315 | 41 | 310 | 2011 · 2020 · 2026 | 49% |
| Neoperreo | 36 | 350 | 104 / 184 / 62 | 328 | 263 | 214 | 2015 · 2022 · 2026 | 14% |
| **Total** | **187** | **1750** | 454 / 466 / 830 | 1628 | 744 | 1441 | | |

---

## 8. Deezer matching and track manifest (`dz_retry.py`, `deezer_manifest.py`)

After selection, 1,006 tracks had no Deezer ID: 176 seed tracks whose search failed and 830 iTunes tracks that had not been looked up on Deezer. `dz_retry.py` matches them in this order (first hit wins):

1. **Catalogue:** the full album catalogue of the artist's Deezer page(s), title match on any title variant (as is, brackets and "feat." stripped, Cyrillic transliterated). Same-name pages are accepted only if their catalogue shares ≥2 titles with the artist's corpus tracks.
2. **ISRC:** ISRCs of the matched MusicBrainz recording → Deezer `/track/isrc:`; a Deezer contributor must match the artist.
3. **Search:** artist-name variants (corpus name, aliases, MusicBrainz name and aliases, Deezer name, transliteration) × title variants.
4. **Cross-script skeleton:** for Arabic-script or Arabizi titles, consonant skeletons that agree (≥0.75) inside the artist's own catalogue, plus a duration within 2 s when the length is known.
5. **Album and length:** Deezer album title ≈ iTunes album name and length within 1 s (translated titles).
6. **Album search:** V.A. compilations and soundtracks, which are absent from artists' album lists, by Deezer album search on the iTunes album name.

A fuzzy title (not equal after bracket stripping) must agree in length within 3 s whenever the iTunes or MusicBrainz length is known. We added this rule after the first full run, which accepted substring matches such as "Bota" → "Bota Bota" and "Acquired Dreams" → "Dream". One further match was rejected by inspection (`MANUAL_REJECT` in the script).

**Result.** 1,581 of 1,750 tracks are on Deezer (744 before this part): Amapiano 343, Asian Underground 325, Kyiv 279, Mahraganat 308, Neoperreo 326. Methods: catalogue 729, search 55, album search 35, cross-script 17, ISRC 1; 169 not found. Match quality (`deezer_match` in `deezer_tracks_manifest.csv`): `corpus` (matched during track selection) 744, `same recording` (length within 3 s) 796, `other version` (remix or edit) 22, `same title, length differs` 12, `unverified (no length)` 7.

**Duplicates found.** 14 pairs of corpus rows resolve to the same Deezer track: cross-script pairs (Wegz "El Bakht"/"البخت", "SKERTY"/"سكرتي", "7elwa Menak"/"حلوة منك"; DJ Totti "XTC"/"إكس تي سي"), spelling variants ("OK"/"O.K.", "The Pilgrim"/"Pilgrim", "Rama Communication(s)", "Tu Puta Esta Loca"/"Tu puta está loca", "2 Late Don't Call"/"2 Late (Dont Call)", Ana Habetek, Bum Bum, two El Dakhlaweya titles) and one track under two artists ("Wada3 Ya Donia", Hamo Bika and Hassan Shakosh). None is a remix: versions and remixes of one title were already collapsed in part 4. The rows stay in `corpus_tracks.csv`, so `track_id` stays stable, but `deezer_manifest.py` marks the later row of each pair (`duplicate_of`) and the analysis skips it: 1,736 unique recordings (Amapiano 350, Asian Underground 347, Kyiv 350, Mahraganat 341, Neoperreo 348; per artist in `data/tracks_per_artist.csv`). A second kind of duplicate concerns iTunes only: in 11 groups (25 rows), iTunes matched different rows to the same iTunes song, sometimes a version of the same title (Bad Gyal "Chulo" / "Chulo pt.2"), sometimes another song (three Amr Haha titles). `dz_retry.py` ignores lengths from such shared IDs.

**Manifests.** `deezer_tracks_manifest.csv` has one row per corpus track: `track_id` (`T` + 0-based row number in `corpus_tracks.csv`), ISRC, Deezer track and artist IDs, our `artist_id` (`<case prefix>-<nnn>`), album and `deezer_match`. In the paper, tracks serve only to confirm each artist's MusicBrainz identity.

---

## 9. Descriptive density

### 9.1 Density of gold-A artists (descriptive, computed before E1)

| Case | MBID | Median MB tags | ≥1 MB genre | Median MB relations | Wikidata | Median Wikipedia langs | In ListenBrainz similar | Deezer artist | Median Deezer fans | Median ListenBrainz users |
|---|---|---|---|---|---|---|---|---|---|---|
| Amapiano | 47% | 0 | 12% | 0 | 12% | 0 | 6% | 93% | 8,100 | 147 |
| Asian Underground | 97% | 0.5 | 40% | 9 | 57% | 1 | 83% | 67% | 4,454 | 3,804 |
| Kyiv | 74% | 0 | 12% | 5 | 0% | 0 | 9% | 38% | 53 | 9.5 |
| Mahraganat | 21% | 0 | 0% | 0 | 5% | 0 | 5% | 42% | 121,455 | 185 |
| Neoperreo | 64% | 0 | 25% | 4 | 22% | 0 | 44% | 78% | 749 | 401 |

---

## 10. Validity notes

### 10.1 Gold-A rewards visibility

The ≥2-sources rule is a precision device, but it is not neutral with respect to what we measure: an artist must be *documented* to pass, and documentation is what metadata density is about.
- **Pass rates track documentation:** Amapiano 89%, Kyiv 72%, Asian Underground 65%, Neoperreo 51%, Mahraganat 49%. The sparse scenes lose more members at the gate.
- **The survivors of a sparse scene are its best-documented members.** This compresses density contrasts between scenes, so measured gaps between scenes are lower bounds.

Mitigation: open-metadata coverage (`src/experiments/e1.py`) is also computed for the excluded artists (`Artists_excluded`).

### 10.2 LLM involvement in gold-A

LLMs did not form seeds. The web verification of section 6.4, however, used a search tool that returns LLM-written summaries next to the result list. Every accepted piece of evidence is a real URL recorded in the CSV, and we counted only hits whose title or URL already showed the connection (e.g. "amapiano duo say winning two SAMAs is surreal" connects 2Point1 to amapiano from the headline alone). The acceptance decision was still partly informed by summaries. The paper's human check (Appendix A.2) asks two annotators whether the cited sources place 50 sampled artists in their scene, and the paper's Limitations disclose this LLM involvement.

### 10.3 Judgment calls that could reasonably go the other way

| Call | Our choice | Effect if reversed |
|---|---|---|
| Cxema line-ups + Cxema NTS + Cxema press = 1 key | Conservative | More Kyiv artists would pass (e.g. Bakunn, E03, Pogulyay) |
| Media groups collapsed (IOL, Scene Media) | Conservative | A few amapiano / mahraganat artists would pass more easily |
| Arca accepted for neoperreo (Wikipedia + Hypebot) | Followed the rule | The seed vocabulary listed Arca as a *collision* example, so rule and domain intuition disagree here |
| Wegz and Rozzma accepted for mahraganat (press ties them to it) | Followed the rule | They contribute many trap tracks, widening what the scene's track list covers |
| Representativeness gate | Added after seeing 4 Hero's catalogue | Post-hoc: fixed before any experiment, but after seeing the corpus |
| Scene periods | Our cut-offs (e.g. amapiano ≥2012, mahraganat ≥2005) | Moving them by a few years changes pool sizes but not the design |
| Ma3azef NTS show as DJ evidence | Treated as track-level | As "press", Abyusif would count as representative |

### 10.4 Deezer duplicate artist pages

Mohamed Ramadan's matched page had 35 fans. When a gold-A artist's matched page has < 100 fans and an identically named page has ≥ 10× the fans, `src/experiments/artists.py` takes the fan count from the larger page (2 artists, `data/deezer_fixes.csv`).

### 10.5 Lessons

- The pilot exposed score-100 matching errors before any number was computed; without it, mahraganat "density" would partly have been a matching-failure rate.
- Caching every response made the six selection iterations cost seconds, and it makes the snapshot reproducible.
- Checking samples rather than totals caught every serious defect: co-credits, remaster dates, iTunes merges, compilation guests, mislabelled evidence.
- In hindsight, the credit split should be fixed before enrichment, the representativeness gate and period cut-offs should be in the protocol from the start, and the genre-article scan of section 6.4 should be used for every case, not only neoperreo.

---

## 11. Reproducing the corpus

```bash
python src/run_all.py --corpus                      # parts 2-6 from the cache, then the whole analysis
python src/run_all.py --corpus --only enrich        # one part only (enrich, review, tracks, dz_retry, deezer_manifest)
python src/corpus/describe.py                                 # statistics
```

The same parts run one by one as `python src/corpus/enrich.py`, `review.py`, `tracks.py`, `dz_retry.py`, `deezer_manifest.py` (same folder).

- **Deterministic from the cache.** We re-ran parts 2–6 from the cache on 16 Dec 2026 in a clean copy: 0 failed requests; `corpus.xlsx`, `goldA_evidence.csv`, `deezer_retry.csv` and `deezer_tracks_manifest.csv` came out identical, and `enriched.xlsx` differed only in run timestamps. Without `data/interim/cache.sqlite` the scripts query the live APIs, and results drift as the sources change. New MusicBrainz calls need a contact in the User-Agent: set `MB_CONTACT`.
- **Not reproducible automatically:** part 1 (reading sources) and the web searches of section 6.4. Their outputs, `seed_tracks.csv`, `seed_sources.xlsx` and `data/raw/goldA_manual_evidence.csv`, are the record of those steps.
- **`Run_meta` sheets** hold the thresholds, rules, algorithm strings and timestamps.
- **Platform-derived values** (Deezer fans and genres, track ranks) are not in the repository (README); parts 2–6 regenerate the files that hold them.

---

## 12. Open items at the end of corpus construction, and where they went

1. Agreement check on gold-A by a second annotator → the LLM panel builds the reference labels; the paper's human check covers 50 artists (Appendix A.2).
2. Contemporary Asian Underground pool → not collected; the case is historical only.
3. Arabic names for mahraganat artists → `src/experiments/s4_arabic.py` (MusicBrainz identities 4 → 8).
4. Deezer lookup for iTunes tracks → done (section 8).
5. E1 per source, including excluded artists → `src/experiments/e1.py`.
6. Failure types → E2 (`src/experiments/e2.py`).
