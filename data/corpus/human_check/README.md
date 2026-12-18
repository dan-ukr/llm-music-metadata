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
| `annotator_1.csv`, `annotator_2.csv` | answers per label and per artist, with the translation flag (added once the annotation is complete) |
