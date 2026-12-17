"""Run the pipeline in order (from the cache if present, otherwise against the live sources).

python code/run_all.py [--corpus] [--from STEP] [--only STEP]
  --corpus  rebuild the corpus (CORPUS.md, parts 2-6) before the analysis steps
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_STEPS = [
    ("enrich", ["enrich.py"]),
    ("review", ["review.py"]),
    ("tracks", ["tracks.py"]),
    ("dz_retry", ["dz_retry.py"]),
    ("deezer_manifest", ["deezer_manifest.py"]),
]
STEPS = [
    ("artists", ["code/artists.py"]),
    ("features", ["code/features.py"]),
    ("e1", ["code/e1.py"]),
    ("e2_inventory", ["code/e2.py", "inventory"]),
    ("evidence", ["code/evidence_fetch.py"]),
    ("gold_b", ["code/gold_b.py"]),
    ("e3", ["code/e3.py"]),
    ("e2_classify", ["code/e2.py", "classify"]),
    ("e2_dilution", ["code/e2.py", "dilution"]),
    ("e4_dev", ["code/e4.py", "dev"]),
    ("e4", ["code/e4.py", "run"]),
    ("s4", ["code/s4_arabic.py"]),
    ("goldb_audit", ["code/goldb_audit.py"]),
    ("e3_decompose", ["code/e3_decompose.py"]),
    ("e4_consistent", ["code/e4_consistent.py"]),
    ("e4c_retrieve", ["code/e4c.py", "retrieve"]),
    ("e4c_evidence", ["code/e4c.py", "evidence"]),
    ("e4c_dev", ["code/e4c.py", "dev"]),
    ("e4c_run", ["code/e4c.py", "run"]),
    ("e4c_score", ["code/e4c.py", "score"]),
    ("e4_diversity", ["code/e4_diversity.py"]),
    ("export_corpus", ["code/export_corpus.py"]),
]


def main():
    args = sys.argv[1:]
    steps = (CORPUS_STEPS if "--corpus" in args else []) + STEPS
    names = [n for n, _ in steps]
    start = names.index(args[args.index("--from") + 1]) if "--from" in args else 0
    only = args[args.index("--only") + 1] if "--only" in args else None
    for name, cmd in steps[start:]:
        if only and name != only:
            continue
        t = time.time()
        print(f"== {name}", flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode:
            sys.exit(f"step {name} failed ({r.returncode})")
        print(f"   {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
