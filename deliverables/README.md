# What is in this directory, and which file to submit

Three Word documents live here and they are **not** three versions of the same
thing. Two are superseded, and one of those two contains claims this project
has since retracted. Read this before sending anything to an examiner.

| File | Status | Submit? |
|---|---|---|
| `CSE400B-Capstone-Report.docx` / `.pdf` | **Current, and the one that matches the department's template.** Built by `scripts/build_capstone_report.py`: 95 pages in the ten-chapter CLO-mapped structure, with the front matter, three appendices, and lists of figures and tables. | **Yes — this one** |
| `CSE400B-MOSAIC-GNN-Report.docx` / `.pdf` | **Current, earlier structure.** Built by `scripts/build_ewu_report.py`, 70 pages, eight chapters. Same findings, same numbers, same source; it predates the CLO template and is kept because the capstone report is generated from its chapter functions. | Only if the eight-chapter form is wanted |
| `ablation/ABLATION_STUDY.docx` / `.md` | **Current.** The ablation on its own, built by `scripts/build_ablation_study.py`: 7 pages, 9 tables, 3 figures. The capstone report now carries the same study in §6.14 and its five subsections, so this file is only needed if the ablation is wanted as a separate document. | Only if asked for separately |
| `MOSAIC_GNN_draft.docx` | Superseded. A journal-style manuscript from an earlier stage. Honest but less complete. | No |
| `MOSAIC_GNN_Blackbook_updated.docx` | **Superseded and unsafe as it stands** — see below. | **No** |

Every number in the current report is checked against the run exports, the
payload and the executed notebook by `scripts/verify_consistency.py`, which
exits non-zero on any disagreement. The ablation study is covered by the same
script: it re-derives every delta in the study from the ablation run's own
export and fails if the document and its tables disagree. Neither superseded
file is covered by that check.

## What is still yours to write in the capstone report

Seven places in `CSE400B-Capstone-Report.docx` carry the heading
**TO BE COMPLETED BY THE STUDENT**, and they are deliberately not filled in:
the certificate of approval (a supervisor's signature), the acknowledgements,
the meeting logbook, the individual contribution statements, the peer
evaluation, the similarity report, and the personal half of the reflective
statement. Those are facts about people and meetings, not about the work, and
inventing them would be the one thing this project has refused throughout.
Each is laid out with the fields a reader expects, so filling them in is
typing rather than drafting. `scripts/verify_consistency.py` fails if the
count of those markers drops, which is a guard against them being quietly
filled with invented content.

The declaration of originality is printed in full with the real names and
student IDs and needs only signatures and dates.

## The ablation study

`ablation/` holds the ablation on its own, for a reader who wants it separately
from the report: seven arms, each removing one component and changing nothing
else, against two yardsticks. Nine CSVs carry the full data — every arm against
all 27 metrics — and three figures carry the shape of it. Its headline is
uncomfortable and stated plainly: removing the clinical covariates costs
0.4594 balanced accuracy, while the largest architectural effect is 0.0172,
and six of the seven removals leave the C-index **unchanged or better**.
Everything in it comes from `runs_pan_cohort/cohort_ablation.json`.

The ablation ran on the primary target only. The `stage_binary` target has no
ablation, which the study says in its own limitations section.

## Why `MOSAIC_GNN_Blackbook_updated.docx` must not be submitted as it stands

Two defects, both verifiable by searching the file.

**It reports leave-one-cancer-out classification metrics, which this project
committed to never reporting.** One figure caption reads:

> "Balanced accuracy (teal), AUROC (green), and C-index (grey) for each
> held-out cohort, with the chance/no-discrimination line at 0.5 marked.
> Balanced accuracy sits well below 0.5 for every cohort (0.25–0.3…)"

and another:

> "THCA showing the strongest AUROC (~0.55) and BLCA the weakest (~0.45, i.e.
> below chance)."

That is the claim the project **retracted**. In a leave-one-cancer-out fold the
held-out cohort contains one class, so balanced accuracy collapses to that
class's recall and Matthews correlation is zero by construction — the metric is
degenerate, not small. The measured values are nothing like 0.25–0.3: the
median single-class recall across the 32 cohorts is **0.986**, 26 cohorts
exceed 0.9 and 8 are exactly 1.000. Section 6.14.1 of the current report sets
out the measurements and the unresolved question they raise. A reader checking
the Blackbook's figure against the exported table would find they disagree.

**It carries dataset sizes from the synthetic-fixture era.** Section 3.1.3
reads:

> "All four cohorts are pooled into a single pan-cancer set of 640 patients."

The real assembled dataset is **32 studies and 10 953 patients**. The document
states the correct figure elsewhere, so it also contradicts itself.

Several table captions in both superseded files also say "across four
cross-validation folds (mean ± sd)". No such run exists for either target:
every headline number comes from one held-out fold, because
`scripts/export_tables.py` builds the tables from the saved primary fold and
`splits[0]` / `preds[0]`. The current report states this in its
threats-to-validity section, and the verifier fails if a multi-fold summary
ever appears while the documents still describe one fold.

## If you want the Blackbook rebuilt

`scripts/build_blackbook.py` edits a copy of the department template in place
and would pull the current numbers and figures through. It was not run for this
revision because it was not asked for. Say the word and it can be regenerated
against the current results, after which it would be covered by the verifier
like everything else.
