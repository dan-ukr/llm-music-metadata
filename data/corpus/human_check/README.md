# Human check of the reference labels

Protocol (paper, App. A.2):

- **Sample.** 10 artists per scene at random (fixed seed) among the artists with reference labels: 50 artists and their 123 reference labels.
- **Tasks.** Two annotators work independently. *Labels*: do the cited source pages connect the artist (or a release, event or compilation they are part of) to this label? *Membership*: do the sources place the artist in the scene? Answers: `yes`, `no` or `unsure`. Annotators judge the extraction from the pages, not whether the label is true of the artist.
- **Languages.** Pages in languages the annotators do not read are judged through machine translation; every judgment that relied on translation is flagged.
- **Reported.** Share of labels judged supported, share of artists placed in their scene, and Cohen's κ between the two annotators, per task.

Files:

| File | Content |
|---|---|
| `sample.csv` | the 50 artists and 123 labels, with the cited pages |
| `annotations_labels.csv` | one row per label (123): `annotator_a` and `annotator_b` answers (`yes`, `no`, `unsure`) and their notes |
| `annotations_membership.csv` | one row per artist (50): the sources that admitted the artist, both answers and notes |

Agreement statistics: `python src/analysis/human_check_agreement.py`.

## Results

- **Labels.** Annotators judged 92% and 90% of labels supported; both judged 86.2% supported and 2.4% unsupported (3 labels, all for one Kyiv artist). Raw agreement 89.4%, with most disagreements involving `unsure`. Cohen's κ is low (.37) because nearly all labels are supported (chance agreement 83%); Gwet's AC1 (supported vs not) is .88.
- **Membership.** Annotators confirmed 100% and 92% of scene memberships. For 2 artists (4%) one annotator found no supporting evidence; for 2 others (4%) only one of the two required sources could be verified.
