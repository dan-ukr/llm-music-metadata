"""Agreement statistics for the human check of the reference labels (paper, Section 2 and App. A.2).

Reads the two annotation files in data/corpus/human_check/ and reports, for each task
(labels, membership): the share each annotator judged supported, the share both judged
supported and unsupported, raw agreement, chance agreement, Cohen's kappa (three answers:
yes / no / unsure) and, for labels, Gwet's AC1 on supported vs not supported.

Usage: python src/analysis/human_check_agreement.py [repo_dir]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
HC = ROOT / "data" / "corpus" / "human_check"


def cohen_kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    return po, pe, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def gwet_ac1(a, b):
    """Gwet's AC1 for two raters on a binary outcome (supported = 'yes')."""
    a = [x == "yes" for x in a]
    b = [x == "yes" for x in b]
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pi = (sum(a) + sum(b)) / (2 * n)
    pe = 2 * pi * (1 - pi)
    return (po - pe) / (1 - pe)


def report(name, df):
    a, b = df.annotator_a.tolist(), df.annotator_b.tolist()
    n = len(df)
    po, pe, k = cohen_kappa(a, b)
    print(f"== {name} ({n} items)")
    print(f"  judged supported: A {a.count('yes') / n:.1%}, B {b.count('yes') / n:.1%}")
    print(f"  both supported {sum(x == y == 'yes' for x, y in zip(a, b)) / n:.1%}, "
          f"both unsupported {sum(x == y == 'no' for x, y in zip(a, b)) / n:.1%}")
    print(f"  raw agreement {po:.1%}, chance agreement {pe:.1%}, Cohen's kappa {k:.2f}")
    if len(set(a)) > 1 and len(set(b)) > 1:
        print(f"  Gwet's AC1 (supported vs not) {gwet_ac1(a, b):.2f}")
    print("  answers (A, B):", pd.crosstab(df.annotator_a, df.annotator_b).to_dict())
    dis = df[df.annotator_a != df.annotator_b]
    print(f"  disagreements: {len(dis)}, of which involving 'unsure': "
          f"{((dis.annotator_a == 'unsure') | (dis.annotator_b == 'unsure')).sum()}")
    both_no = df[(df.annotator_a == "no") & (df.annotator_b == "no")]
    if len(both_no):
        print("  rejected by both:", both_no[["artist_id", "artist"] + (["label"] if "label" in df else [])].to_dict("records"))


if __name__ == "__main__":
    report("Labels", pd.read_csv(HC / "annotations_labels.csv"))
    report("Membership", pd.read_csv(HC / "annotations_membership.csv"))
