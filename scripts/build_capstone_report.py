"""Build the capstone report in the department's CLO-mapped structure.

    python scripts/build_capstone_report.py

The department's template ("Structure of the Capstone Report and Mapping to
CLOs") fixes ten chapters, a front matter and three appendices, and maps each
to a course learning outcome. This script produces exactly that structure.

It does NOT rewrite the project's findings. Every results section is the same
text, built by the same functions, reading the same run exports as
scripts/build_ewu_report.py; only the order and the numbering change, and the
chapters the template requires but the earlier structure had no place for are
written here. Both builders therefore cannot disagree about a number: there is
one source for each.

What that means in practice:

  * sections carried over keep their text and are renumbered, in the heading
    and in every cross-reference inside the prose, through RENUMBER below;
  * sections the template requires and the project had not written -- the
    requirement specification, the design alternatives, the impact and
    sustainability assessments, the whole of project management and cost --
    are written here, from this project's own measurements wherever a
    measurement exists;
  * the parts that are facts about people rather than about the work --
    the declaration, the certificate, the acknowledgements, the logbook,
    individual contributions, peer evaluation, the similarity report -- are
    laid out with the fields a reader expects and left for the student to
    complete. They are NOT invented. A capstone report that fabricates a
    meeting log or a supervisor's approval is worse than one that ships with
    a blank to fill in, and an examiner checks those pages first.

Run `--check-refs` to list every cross-reference in the finished document and
whether it resolves to a heading that exists.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_ewu_report as R                                    # noqa: E402

# --------------------------------------------------------------------------- #
# Renumbering
# --------------------------------------------------------------------------- #
# Old section number -> new one. Every entry is a section whose TEXT is reused
# unchanged; the sections written fresh in this file are not in the map because
# they never had an old number. A reference to an old number that is not here
# is left alone and then reported by --check-refs, so a forgotten mapping is
# caught rather than silently printed wrong.
RENUMBER: Dict[str, str] = {
    # Chapter 1 keeps its opening, and gains motivation, scope and a new
    # organisation paragraph that describes the structure actually used.
    "1.1": "1.1", "1.2": "1.3", "1.3": "1.4",
    # Old chapter 2 (problem analysis) becomes the requirement chapter.
    "2.1": "3.1", "2.2": "3.2", "2.3": "3.3",
    # Old chapter 3 (literature) becomes the review half of chapter 2.
    "3.1": "2.2", "3.2": "2.3", "3.3": "2.4", "3.4": "2.5", "3.5": "2.6",
    "3.6": "2.7", "3.7": "2.8",
    # Old chapter 4 splits: the data and preprocessing are implementation,
    # the graph, the model and the mathematics are design, and the evaluation
    # protocol belongs with the testing chapter that uses it.
    "4.1": "5.3", "4.2": "5.4", "4.3": "4.2", "4.4": "4.3", "4.5": "4.4",
    "4.6": "6.2", "4.7": "4.5",
    # Old chapter 5 splits the same way: environment and settings are
    # implementation, metric definitions and statistics are testing.
    "5.1": "5.1", "5.2": "5.5", "5.3": "5.6", "5.4": "6.3", "5.5": "6.4",
    # Chapter 6 keeps its order and shifts by four, after the four sections
    # that now open the testing chapter.
    **{f"6.{i}": f"6.{i + 4}" for i in range(1, 21)},
    "6.14.1": "6.18.1",
    # Impact keeps its first three; sustainability leaves for chapter 8.
    "7.1": "7.1", "7.2": "7.2", "7.3": "7.3", "7.4": "8.1",
    # The conclusion moves to the end of a ten-chapter report.
    "8.1": "10.1", "8.2": "10.2", "8.3": "10.3",
}

# Chapter-level references in retained prose. Only chapter 6 is referred to by
# number in text that survives; the rest are listed so that a sentence added
# later cannot quietly point at the old structure.
RECHAPTER: Dict[str, str] = {"1": "1", "2": "3", "3": "2", "4": "4",
                             "5": "5", "6": "6", "7": "7", "8": "10"}

RETITLE: Dict[str, str] = {
    # new number -> the heading the department's template asks for. The
    # text of these sections is unchanged; only the title is, so that a
    # reader mapping the report to the CLO table finds the words it uses.
    "3.2": "3.2 Stakeholders and Constraints",
    "8.1": "8.1 Sustainability and Environmental Impact Assessment",
    "10.1": "10.1 Summary of Achievements",
}


_SEC_RUN = re.compile(
    r"(Sections?\s+)"
    r"((?:\d+\.\d+(?:\.\d+)?)"
    r"(?:(?:,\s+|\s+and\s+|\s+to\s+|\s*[-–]\s*)\d+\.\d+(?:\.\d+)?)*)")
_CH_RUN = re.compile(r"(Chapters?\s+)(\d+)")
_HEAD = re.compile(r"^(\d+\.\d+(?:\.\d+)?)(\s+)")


def renum(text: str) -> str:
    """Rewrite this document's own cross-references to the new numbering.

    Only numbers introduced by the words "Section", "Sections", "Chapter" or
    "Chapters" are touched, and a heading's own leading number. A bare decimal
    in the prose -- a p-value, a balanced accuracy -- is never a reference and
    is never rewritten, which is the reason for matching the word in front of
    it rather than the number alone.
    """
    if not isinstance(text, str) or not text:
        return text

    def sec(m):
        return m.group(1) + re.sub(
            r"\d+\.\d+(?:\.\d+)?",
            lambda k: RENUMBER.get(k.group(0), k.group(0)), m.group(2))

    out = _SEC_RUN.sub(sec, text)
    out = _CH_RUN.sub(
        lambda m: m.group(1) + RECHAPTER.get(m.group(2), m.group(2)), out)
    # A heading carries its number at the very start, with no cue word.
    m = _HEAD.match(out)
    if m and m.group(1) in RENUMBER:
        out = RENUMBER[m.group(1)] + m.group(2) + out[m.end():]
    return out


def _wrap_text_args(fn, positions):
    """Return fn with the named positional/keyword string arguments renumbered."""
    def wrapped(*args, **kwargs):
        args = list(args)
        for i in positions:
            if isinstance(i, int):
                if i < len(args):
                    args[i] = renum(args[i])
            elif i in kwargs:
                kwargs[i] = renum(kwargs[i])
        return fn(*args, **kwargs)
    return wrapped


CAPTIONS: List[Tuple[str, str]] = []


ORIG = {}


def _snapshot() -> None:
    """Remember the builder's own text helpers, once."""
    if ORIG:
        return
    for name in ("section", "para", "rich", "bullets", "caption", "formula",
                 "chapter"):
        ORIG[name] = getattr(R, name)


class shimmed:
    """Renumber everything a carried-over section emits, for its call only.

    The shim is NOT installed globally. Sections written in this file already
    use the new numbering, and running their text through the map would
    rewrite correct references into wrong ones -- the map is not idempotent,
    so 6.10 becomes 6.14 and then 6.18. Only the functions imported from the
    earlier builder are called inside this context.
    """

    def __enter__(self):
        _snapshot()
        _para = ORIG["para"]

        def section(doc, text, size=12):
            text = renum(text)
            num = text.split(" ", 1)[0]
            text = RETITLE.get(num, text)
            R.TOC_ENTRIES.append((2, text, text))
            _para(doc, text, size=size, bold=True, align="left",
                  space_before=10, space_after=8, style="Heading 2",
                  color=R.BLACK)

        def rich(doc, parts, **kw):
            return ORIG["rich"](doc, [(renum(t), b) for t, b in parts], **kw)

        def bullets(doc, items, **kw):
            # An item is a string or a (bold lead, rest) tuple; renumbering
            # only the strings silently skipped every tuple, which is where
            # two stale references survived the first build.
            fixed = [tuple(renum(part) for part in i)
                     if isinstance(i, tuple) else renum(i) for i in items]
            return ORIG["bullets"](doc, fixed, **kw)

        def caption(doc, label, text, **kw):
            text = renum(text)
            CAPTIONS.append((label, text))
            return ORIG["caption"](doc, label, text, **kw)

        R.section = section
        R.para = _wrap_text_args(_para, [1])
        R.formula = _wrap_text_args(ORIG["formula"], [1])
        R.rich, R.bullets, R.caption = rich, bullets, caption
        return self

    def __exit__(self, *exc):
        for name, fn in ORIG.items():
            setattr(R, name, fn)
        return False


class relabel:
    """Rewrite an appendix letter in headings, captions and prose.

    Applied on top of `shimmed`, so a carried-over appendix keeps its text
    and its renumbered cross-references but stops claiming to be Appendix A.
    """

    def __init__(self, old: str, new: str):
        self.old, self.new = old, new

    def _fix(self, text):
        if not isinstance(text, str):
            return text
        text = re.sub(r"^%s\.(\d)" % self.old, self.new + r".\1", text)
        return re.sub(r"\b(Table|Figure) %s(\d)" % self.old,
                      r"\1 %s\2" % self.new, text)

    def __enter__(self):
        self._sec, self._cap, self._par = R.section, R.caption, R.para

        def section(doc, text, size=12):
            return self._sec(doc, self._fix(text), size=size)

        def caption(doc, label, text, **kw):
            return self._cap(doc, self._fix(label), self._fix(text), **kw)

        def para(doc, text="", **kw):
            return self._par(doc, self._fix(text), **kw)

        R.section, R.caption, R.para = section, caption, para
        return self

    def __exit__(self, *exc):
        R.section, R.caption, R.para = self._sec, self._cap, self._par
        return False


def record_caption(label: str, text: str) -> None:
    """Record a caption emitted by this file, for the lists of figures."""
    CAPTIONS.append((label, text))


class no_chapter:
    """Silence a reused function's own chapter heading.

    Four of the carried-over functions open with chapter(); in the new
    structure this file writes the chapter headings itself, with the
    template's titles and numbers.
    """

    def __enter__(self):
        self._real = R.chapter
        R.chapter = lambda *a, **k: None
        return self

    def __exit__(self, *exc):
        R.chapter = self._real
        return False


# --------------------------------------------------------------------------- #
# Small helpers for the sections written here
# --------------------------------------------------------------------------- #
def P(doc, text, **kw):
    R.para(doc, text, **kw)


def head(doc, text):
    R.section(doc, text)


def spec_table(doc, n, cap, header, rows, widths=None, font=9.0):
    # Tables written here do not pass through the shimmed caption(), so they
    # have to be recorded for the list of tables explicitly; without this
    # every table this file contributes was missing from that list.
    label = n.t()
    CAPTIONS.append((label + ":", cap))
    R.rows_table(doc, label, cap, header, rows, widths=widths, font=font)
    # A long table runs over a page break, and a continuation page of bare
    # numbers with no column names on it cannot be read.
    try:
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
        tbl = doc.tables[-1]
        pr = tbl.rows[0]._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        pr.append(el)
    except Exception:                                          # pragma: no cover
        pass


def blank_field(doc, label, lines=1):
    """A field for the student to complete, printed as a rule to write on."""
    R.para(doc, label + "  " + "_" * max(10, 64 - len(label)),
           align="left", space_after=6)
    for _ in range(lines - 1):
        R.para(doc, "_" * 70, align="left", space_after=6)


def to_fill(doc, what: str):
    """A visible, unmissable marker that something is the student's to write."""
    R.rich(doc, [("TO BE COMPLETED BY THE STUDENT. ", True), (what, False)],
           space_after=10)


# --------------------------------------------------------------------------- #
# Front matter
# --------------------------------------------------------------------------- #
def declaration(doc, date: str):
    R.para(doc, "Declaration of Originality", size=16, bold=True,
           align="center", space_after=16, color=R.BLACK)
    P(doc, "We declare that this report and the work it describes are our "
           "own, carried out for the course CSE400B in the Department of "
           "Computer Science and Engineering at East West University. The "
           "work has not been submitted, in whole or in part, for any other "
           "degree or qualification at this or any other institution.")
    P(doc, "Every source we have drawn on is cited in the References, and "
           "every passage taken from another author is quoted and "
           "attributed. The data analysed here is public and was obtained "
           "from the cBioPortal for Cancer Genomics API under the terms "
           "that govern The Cancer Genome Atlas; no part of it was "
           "generated by us and none of it is presented as ours.")
    P(doc, "Every quantitative result in this report was produced by a run "
           "that was actually executed. No figure in any table was "
           "estimated, interpolated, carried over from another "
           "configuration, or written by hand. Where a planned experiment "
           "did not run, the report says so and reports it as not run.")
    R.para(doc, "", space_after=12)
    for name, sid in R.AUTHORS:
        R.para(doc, f"{name}  ({sid})", size=11, align="left", space_after=2)
        R.para(doc, "Signature: " + "_" * 34 + "      Date: " + "_" * 14,
               size=11, align="left", space_after=14)
    doc.add_page_break()


def certificate(doc, date: str):
    R.para(doc, "Certificate of Approval", size=16, bold=True,
           align="center", space_after=16, color=R.BLACK)
    names = ", ".join(n for n, _ in R.AUTHORS[:-1])
    P(doc, f"This is to certify that the project report entitled "
           f"“{R.TITLE}” submitted by {names} and "
           f"{R.AUTHORS[-1][0]} has been carried out under my supervision "
           f"and is approved for submission in partial fulfilment of the "
           f"requirements of the course CSE400B in the Department of "
           f"Computer Science and Engineering, East West University.")
    R.para(doc, "", space_after=26)
    to_fill(doc, "This page requires the supervisor's signature and the "
                 "date of approval. It is printed with the fields a reader "
                 "expects and is deliberately left unsigned: an approval is "
                 "the supervisor's act, not the authors' and not this "
                 "document's.")
    R.para(doc, "", space_after=20)
    R.para(doc, "_" * 42, align="left", space_after=2)
    R.para(doc, "Dr. Ahmed Wasif Reza", size=11, bold=True, align="left",
           space_after=2)
    R.para(doc, "Professor, Department of Computer Science & Engineering",
           size=11, align="left", space_after=2)
    R.para(doc, "East West University  (Supervisor)", size=11, align="left",
           space_after=18)
    R.para(doc, "_" * 42, align="left", space_after=2)
    R.para(doc, "Chairperson, Department of Computer Science & Engineering",
           size=11, align="left", space_after=2)
    R.para(doc, "East West University", size=11, align="left")
    doc.add_page_break()


def abstract(doc, x, A, S):
    R.para(doc, "Abstract", size=16, bold=True, align="center",
           space_after=16, color=R.BLACK)
    pan = A.get("cohort_descriptives") or {}
    P(doc, "Multi-omic prognostic models are routinely reported to "
           "outperform clinical baselines, but the comparison that would "
           "establish it — the same patients, the same folds, a "
           "clinical-only model fitted alongside — is usually absent, "
           "and the feature space is usually selected on the same data the "
           "model is scored on. This project asks whether molecular "
           "features add prognostic information beyond clinical covariates "
           "when that comparison is actually made.")
    P(doc, f"A pan-cancer dataset of {R.fv(pan.get('patients'), 0)} patients "
           f"across {R.fv(pan.get('cohorts'), 0)} TCGA studies, carrying "
           f"{R.fv(pan.get('events'), 0)} deaths, was assembled from the "
           "cBioPortal public API over a feature space fixed before any "
           "analysis: the 468-gene MSK-IMPACT clinical panel, which "
           "resolves to 469 gene symbols and is identical for every cohort, "
           "so no gene can have been chosen because it helped the outcome. "
           "MOSAIC-GNN, the proposed model, couples a relational "
           "gene-level graph with functional-module pooling, a learned "
           "patient graph and a disentangling objective, and is trained "
           "jointly for tissue-of-origin classification and survival.")
    P(doc, "On a held-out fold of the primary target the model reaches a "
           f"C-index of {R.fv(x.g('cohort', 'mosaic_c_index'), 4)}, an AUROC "
           f"of {R.fv(x.g('cohort', 'mosaic_auroc'), 4)} and a balanced "
           f"accuracy of {R.fv(x.g('cohort', 'mosaic_balanced_accuracy'), 4)}"
           ", against a panel of more than twenty established comparators "
           "fitted on exactly the same folds, with paired bootstrap tests "
           "and Benjamini-Hochberg correction. The audit that surrounds "
           "that number is the substance of this report: a label "
           "permutation null, a measured run-to-run noise floor, a "
           "generalisation-gap analysis, a component ablation, a "
           "leave-one-cancer-out transfer experiment over all 32 cohorts, "
           "and an internal consistency check that re-derives every pooled "
           "metric from its own per-class table.")
    P(doc, "The honest summary is mixed, and the report states it as such. "
           "The molecular blocks do add information beyond the clinical "
           "covariates on survival ranking, and the ablation shows the "
           "two-level graph design contributing a small but measurable "
           "amount. On classification the proposed model does not beat the "
           "strongest conventional comparator, the clinical covariates "
           "dominate every architectural component by an order of "
           "magnitude, two of the seven ablated components cannot be "
           "distinguished from noise, and the primary model's calibration "
           "is poor. Each of these is reported with the measurement that "
           "establishes it rather than left for a reader to discover.")
    R.para(doc, "Keywords: multi-omic integration; graph neural networks; "
                "pan-cancer prognosis; survival analysis; TCGA; "
                "reproducibility; model auditing.", italic=True,
           space_after=8)
    doc.add_page_break()


def acknowledgements(doc):
    R.para(doc, "Acknowledgements", size=16, bold=True, align="center",
           space_after=16, color=R.BLACK)
    to_fill(doc, "Acknowledgements are personal and are left to the "
                 "authors. The paragraph below is a factual statement of "
                 "what the work depended on, which belongs here whatever "
                 "else is added; the thanks themselves should be written "
                 "by the team.")
    P(doc, "This work used data generated by The Cancer Genome Atlas "
           "Research Network and redistributed through the cBioPortal for "
           "Cancer Genomics. The analysis rests entirely on open-source "
           "software, principally PyTorch, scikit-learn, scikit-survival, "
           "pandas, NumPy, XGBoost, LightGBM, lifelines and Matplotlib, "
           "each used within its licence. We thank the patients whose "
           "donated samples make this kind of study possible; they are the "
           "reason the data exists and the reason its analysis carries an "
           "obligation to be accurate.")
    doc.add_page_break()


def list_of(doc, title: str, entries, measured=None):
    """A list of figures or tables, with page numbers when measured."""
    R.para(doc, title, size=16, bold=True, align="left", space_after=12,
           color=R.BLACK)
    if not entries:
        R.para(doc, "[none]", italic=True)
        doc.add_page_break()
        return
    pages = {}
    if measured:
        for _lv, text, page in measured:
            pages[text] = page
    for label, text in entries:
        short = text if len(text) <= 92 else text[:89].rstrip() + "…"
        R.toc_line(doc, 2, f"{label} {short}", pages.get(label + " " + text))
    doc.add_page_break()


# --------------------------------------------------------------------------- #
# Chapter 1 - the sections the earlier structure had no place for
# --------------------------------------------------------------------------- #
def ch1_motivation(doc, x, n, A):
    head(doc, "1.2 Motivation and Significance")
    P(doc, "The motivation is a gap between what the multi-omic literature "
           "claims and what it demonstrates. Papers in this area routinely "
           "report that molecular data improves prognosis, and routinely "
           "omit the one comparison that would establish it: a "
           "clinical-only model fitted on the same patients and the same "
           "folds, scored with the same metrics. Without it the reported "
           "improvement is measured against nothing, and a reader cannot "
           "tell whether the molecular blocks contributed or whether the "
           "clinical covariates alone would have done as well.")
    P(doc, "A second gap is methodological. The feature space in these "
           "studies is commonly chosen by ranking genes on the pooled "
           "dataset, which leaks the outcome into the features in a way no "
           "subsequent cross-validation can undo. The resulting numbers "
           "look strong and mean little. This project fixes the feature "
           "space before any analysis, to a clinical panel designed years "
           "earlier for a different purpose, and accepts whatever "
           "performance that costs.")
    P(doc, "The significance of answering the question honestly runs in "
           "both directions. If molecular features do add information, the "
           "case for sequencing in prognosis is strengthened by evidence "
           "rather than by assertion. If they do not, or add less than is "
           "claimed, that is worth knowing before clinical effort and "
           "patient expense are committed to acquiring them. A negative "
           "result, properly measured, is a contribution; an unaudited "
           "positive one is not.")


def ch1_scope(doc, x, n, A):
    head(doc, "1.5 Scope and Delimitations")
    P(doc, "In scope: the assembly of a pan-cancer multi-omic dataset over "
           "a pre-committed gene panel; the design, implementation and "
           "training of the proposed two-level graph model; its evaluation "
           "against a panel of established comparators on identical folds "
           "with paired statistical testing; an audit of that evaluation "
           "consisting of a permutation null, a measured noise floor, a "
           "generalisation-gap analysis, a component ablation and a "
           "leave-one-cancer-out transfer experiment; and attribution "
           "analysis at gene, module and patient level.")
    R.bullets(doc, [
        "Out of scope: prospective or clinical validation of any kind. "
        "Nothing in this report was tested on a patient, and no output of "
        "this system may be used to inform care.",
        "Out of scope: data beyond what the cBioPortal API redistributes "
        "for the TCGA PanCancer Atlas studies. No private cohort, no "
        "institutional data and no imaging were used.",
        "Out of scope: hyperparameter search at the scale the architecture "
        "would reward. The settings were chosen from a measured cost model "
        "to fit the available compute, and the report states what that "
        "cost, rather than implying the configuration is optimal.",
        "Out of scope: methylation as a fourth omic block. The loader "
        "supports it and the assembled studies do not supply it uniformly, "
        "so it was not used.",
        "Delimitation: the headline numbers come from a single held-out "
        "fold rather than a fold mean, for reasons of compute that "
        "Chapter 9 quantifies and Section 6.24 treats as a threat to "
        "validity.",
    ])


def ch1_organization(doc, x, n, A):
    head(doc, "1.6 Organization of the Report")
    P(doc, "Chapter 2 sets out the theoretical background the design rests "
           "on and reviews the existing work, ending with the gap this "
           "project addresses. Chapter 3 turns that gap into a "
           "specification: stakeholders, functional and non-functional "
           "requirements, constraints and a feasibility analysis. "
           "Chapter 4 presents the design — the alternatives "
           "considered, the architecture chosen and the mathematics of "
           "each component. Chapter 5 records the implementation: the "
           "tools and frameworks, why each was chosen, how the data was "
           "prepared and what the settings were.")
    P(doc, "Chapter 6 is the longest and carries the evidence. It opens "
           "with the test plan and the definitions of every metric and "
           "statistical procedure used, then reports the results and "
           "analyses them, and closes by testing each of the objectives of "
           "Section 1.4 against what was measured. Chapter 7 assesses "
           "societal, health, safety, legal and cultural impact; Chapter 8 "
           "assesses sustainability and the ethical and professional "
           "obligations that follow; Chapter 9 records the project "
           "management, the schedule as planned against as executed, the "
           "cost and the risks. Chapter 10 concludes, states the "
           "limitations plainly, sets out future work and reflects on what "
           "was learned. The appendices hold the logbook and contribution "
           "statements, the similarity report, and the user manual with "
           "the repository link.")


# --------------------------------------------------------------------------- #
# Chapter 2 - theoretical background (CLO1)
# --------------------------------------------------------------------------- #
def ch2_theory(doc, x, n, A):
    R.chapter(doc, "2", "Background and Literature Review")
    head(doc, "2.1 Theoretical Background and Foundational Concepts")
    P(doc, "Four bodies of theory meet in this project: graph "
           "representation learning, survival analysis, representation "
           "disentanglement through adversarial training, and the "
           "statistics of comparing predictive models. This section states "
           "each at the level the design depends on. The formal "
           "definitions of the model's own operators are given in "
           "Section 4.5, and the metrics and tests are defined in "
           "Sections 6.3 and 6.4; what follows is the reasoning those "
           "formulations rest on.")

    R.rich(doc, [("Graph representation learning. ", True),
                 ("A graph neural network computes a representation of each "
                  "node by repeatedly aggregating the representations of "
                  "its neighbours. The reason to use one here is that "
                  "genes are not independent features: they act through "
                  "pathways, complexes and regulatory relationships, and a "
                  "model that treats a gene's three omic measurements as "
                  "three unrelated columns discards that structure. "
                  "Attention-based aggregation weights each neighbour "
                  "rather than averaging them, which matters when an edge "
                  "set is inferred from correlation and some edges are "
                  "spurious. A relational network goes further by giving "
                  "each edge a type and learning a separate transformation "
                  "per type, so that a co-expression relationship and a "
                  "co-alteration relationship are not forced to mean the "
                  "same thing.", False)])
    R.rich(doc, [("Why two levels. ", True),
                 ("A gene-level graph alone produces one vector per gene "
                  "and leaves the question of how to pool several hundred "
                  "of them into a patient representation. Pooling by "
                  "averaging discards which genes mattered; pooling by a "
                  "learned attention over individual genes is "
                  "unstable at this sample size. Grouping genes into "
                  "functional modules first, pooling within a module and "
                  "then attending over modules, gives a representation "
                  "whose units are interpretable and whose parameter count "
                  "does not scale with the gene count. The patient graph "
                  "is the second level: patients similar in representation "
                  "space exchange information, which is a form of "
                  "regularisation and the mechanism by which a rare cohort "
                  "can borrow strength from a common one.", False)])
    R.rich(doc, [("Survival analysis. ", True),
                 ("A survival outcome is not a label. It is a time and a "
                  "censoring indicator, and the censoring is informative "
                  "about what is not known rather than about the patient. "
                  "Treating survival as binary classification at a fixed "
                  "horizon throws away every patient censored before it. "
                  "The Cox partial likelihood avoids this by scoring only "
                  "the ordering of events within risk sets, which is why "
                  "it is paired here with a discrete-time hazard head: the "
                  "first supplies a well-behaved ranking objective, the "
                  "second supplies absolute probabilities over intervals. "
                  "Concordance, the metric that follows from the first, "
                  "measures whether the model orders patients correctly "
                  "and is invariant to any monotone transformation of the "
                  "risk score.", False)])
    R.rich(doc, [("Disentanglement and domain shift. ", True),
                 ("Pan-cancer data is a mixture of domains: a model can "
                  "reach a high apparent accuracy by learning which "
                  "cohort a patient belongs to and predicting that "
                  "cohort's base rate. The counter-measure used here is a "
                  "gradient reversal layer, which trains an adversary to "
                  "predict the cohort from part of the representation "
                  "while the encoder is trained to make that prediction "
                  "fail, so the shared part of the representation retains "
                  "what generalises across cohorts. Whether it succeeded "
                  "is an empirical question; Section 6.14 reports that the "
                  "answer is weaker than the design predicted.", False)])
    R.rich(doc, [("Comparing models honestly. ", True),
                 ("Two models evaluated on the same patients produce "
                  "correlated errors, so an unpaired comparison "
                  "understates the evidence while an uncorrected sweep "
                  "over twenty comparators and several metrics overstates "
                  "it. The paired bootstrap addresses the first by "
                  "resampling patients and recomputing both models on "
                  "each resample; the Benjamini-Hochberg procedure "
                  "addresses the second by controlling the proportion of "
                  "false discoveries among the comparisons called "
                  "significant. Neither is optional at this number of "
                  "comparisons, and both are applied in Section 6.12.",
                  False)])


# --------------------------------------------------------------------------- #
# Chapter 3 - requirement specification (CLO2)
# --------------------------------------------------------------------------- #
def ch3_functional(doc, x, n, A):
    head(doc, "3.4 Functional Requirements")
    P(doc, "The requirements below were written from the question of "
           "Section 1.3 and are the specification the implementation was "
           "built against. Each is verifiable, and the right-hand column "
           "names the section of Chapter 6 or the artefact that "
           "demonstrates it rather than asserting that it was met.")
    rows = [
        ["FR-1", "Acquire multi-omic and clinical data for every TCGA "
                 "PanCancer Atlas study from the cBioPortal API, "
                 "restricted to a gene panel fixed before any analysis",
         "Section 6.5"],
        ["FR-2", "Merge the per-study exports into one patient-level "
                 "matrix over a single shared feature space, with "
                 "survival time and censoring attached",
         "Section 6.5"],
        ["FR-3", "Fit every preprocessing step inside the training fold "
                 "only, so that no statistic of the held-out patients "
                 "reaches the model", "Section 5.4"],
        ["FR-4", "Construct a typed gene-level graph and assign genes to "
                 "functional modules", "Section 4.2"],
        ["FR-5", "Learn a patient-level graph during training rather than "
                 "fixing it in advance", "Section 4.3"],
        ["FR-6", "Produce, from one forward pass, a tissue-of-origin "
                 "class distribution and a survival risk score with "
                 "interval hazards", "Section 6.6"],
        ["FR-7", "Produce per-gene and per-module attributions and a "
                 "patient-level subnetwork", "Section 6.19"],
        ["FR-8", "Fit a panel of established comparators on exactly the "
                 "same folds as the proposed model", "Section 6.10"],
        ["FR-9", "Report the full metric panel for every model and test "
                 "differences with a paired procedure and multiplicity "
                 "correction", "Sections 6.6 and 6.12"],
        ["FR-10", "Export every table and figure to disk as a file that "
                  "the report is built from", "Appendix C"],
        ["FR-11", "Resume every phase after an interruption without "
                  "repeating completed work", "Section 9.4"],
        ["FR-12", "Verify that every number printed in the report and the "
                  "notebook matches the run exports", "Appendix C"],
    ]
    spec_table(doc, n, "Functional requirements, each with the evidence "
                       "that demonstrates it. A requirement whose evidence "
                       "is a section of Chapter 6 is demonstrated by a "
                       "measurement, not by inspection of the code.",
               ["ID", "Requirement", "Demonstrated in"], rows,
               widths=[0.6, 4.3, 1.4], font=9.0)


def ch3_nonfunctional(doc, x, n, A):
    head(doc, "3.5 Non-Functional Requirements")
    P(doc, "The non-functional requirements are unusually load-bearing in "
           "this project, because the constraint that shaped almost every "
           "decision — a CPU-only container rebuilt roughly every "
           "forty-five minutes — is a non-functional one. They are "
           "stated with the measurement that establishes whether each was "
           "met, and NFR-4 was met only partially, which is recorded here "
           "rather than in a footnote.")
    rows = [
        ["NFR-1", "Reproducibility", "A fixed seed, pinned library "
         "versions and a single runnable script reproduce the pipeline",
         "Met. Two independent executions of the reduced configuration "
         "agreed to 0.0003 balanced accuracy"],
        ["NFR-2", "Traceability", "Every number in every document is "
         "derived from a file a run wrote",
         "Met. An automated verifier re-derives them and exits non-zero on "
         "disagreement"],
        ["NFR-3", "Restartability", "No phase loses more than one fit when "
         "the container is rebuilt",
         "Met. Phase markers and epoch-level checkpoints; see Section 9.4"],
        ["NFR-4", "Runtime budget", "The full schedule completes within "
         "the compute available",
         "Partially met. The ablation ran at reduced settings and the "
         "permutation null at four permutations; the second target has no "
         "ablation at all"],
        ["NFR-5", "Memory ceiling", "Every model fits in the container's "
         "memory at pan-cancer scale",
         "Not met by one comparator. Random survival forest was "
         "OOM-killed and is reported as not run"],
        ["NFR-6", "No leakage", "No held-out statistic influences "
         "training", "Met by construction: pre-committed panel, "
         "fold-internal preprocessing, and a permutation null in "
         "Section 6.15 that would expose a breach"],
        ["NFR-7", "Interpretability", "Predictions are attributable to "
         "genes, modules and neighbours",
         "Met. Section 6.19 reports the attributions"],
        ["NFR-8", "Portability", "The pipeline runs on CPU without "
         "specialised hardware, on open-source software used within its "
         "licence", "Met. Every dependency is open-source; see "
         "Section 5.1"],
    ]
    spec_table(doc, n, "Non-functional requirements and the status of "
                       "each. Two are not fully met and say so; the status "
                       "column records the measurement rather than an "
                       "intention.",
               ["ID", "Quality", "Requirement", "Status as measured"], rows,
               widths=[0.55, 1.0, 2.1, 2.65], font=8.0)


def ch3_feasibility(doc, x, n, A):
    head(doc, "3.6 Feasibility Analysis")
    R.rich(doc, [("Technical feasibility. ", True),
                 ("Every component of the design has an established "
                  "implementation path: relational attention, attention "
                  "pooling, straight-through top-k selection for the "
                  "learned patient graph, a Cox partial likelihood and a "
                  "gradient reversal layer are all standard constructions. "
                  "The risk was never whether they could be built but "
                  "whether they could be trained to convergence at this "
                  "sample size, and Section 6.9's noise floor and "
                  "Section 6.8's generalisation gap are the measurements "
                  "that answer it.", False)])
    R.rich(doc, [("Computational feasibility. ", True),
                 ("This was the binding constraint and it was settled by "
                  "measurement rather than by estimate. One epoch over "
                  "5 841 training patients at 200 genes was timed at "
                  "137.9 s, which puts a 20-epoch fit at roughly 35 to 46 "
                  "minutes depending on the split. The full schedule was "
                  "then ordered by value per minute and each phase was "
                  "sized against that measured rate; Section 9.3 gives the "
                  "resulting budget and what it actually cost.", False)])
    R.rich(doc, [("Data feasibility. ", True),
                 ("The data is public, redistributed in a uniform schema "
                  "by the cBioPortal API, and carries no individual "
                  "identifiers. No ethical approval was required for "
                  "secondary analysis of it and none was sought; "
                  "Section 8.2 states the obligations that still apply. "
                  "The risk here was coverage rather than access: not "
                  "every study supplies every omic block, and the "
                  "methylation block was dropped for that reason.",
                  False)])
    R.rich(doc, [("Economic feasibility. ", True),
                 ("The monetary cost of the project was zero. The data is "
                  "free, every library is open-source and the compute was "
                  "provided. The real cost is compute time, which "
                  "Section 9.3 reports in the unit that was actually "
                  "measured.", False)])
    R.rich(doc, [("Schedule feasibility. ", True),
                 ("The schedule was feasible only because the pipeline was "
                  "made restartable. In a container rebuilt roughly every "
                  "forty-five minutes, a four-hour phase that cannot "
                  "resume never completes. Section 9.2 sets the planned "
                  "schedule against what was executed and Section 9.4 "
                  "records this as the risk that most shaped the work.",
                  False)])


# --------------------------------------------------------------------------- #
# Chapter 4 - design alternatives (CLO3)
# --------------------------------------------------------------------------- #
def ch4_alternatives(doc, x, n, A):
    R.chapter(doc, "4", "System Design")
    head(doc, "4.1 Alternative Solutions and Design Decisions")
    P(doc, "Five decisions determined the shape of the system. Each had a "
           "defensible alternative, each alternative was rejected for a "
           "stated reason, and in three cases the evidence that bears on "
           "the decision was measured later and is cited here. Where that "
           "evidence does not support the decision as strongly as the "
           "design assumed, this section says so.")
    rows = [
        ["Feature space",
         "Rank genes by association on the pooled dataset, or select per "
         "fold",
         "Fix the 468-gene MSK-IMPACT clinical panel before any analysis",
         "Pooled ranking leaks the outcome into the features and no "
         "cross-validation can undo it. The panel was designed years "
         "earlier for a clinical purpose, so no gene in it can have been "
         "chosen because it helped here. The cost is accepted: the panel "
         "is enriched for recurrently mutated genes and is not a neutral "
         "sample of the genome"],
        ["Omic fusion",
         "Concatenate the blocks into one long vector and fit a dense "
         "network",
         "Per-gene fusion of the three blocks, then a typed gene graph",
         "Concatenation discards the fact that three measurements of the "
         "same gene describe one object, and makes the parameter count "
         "scale with blocks times genes. Measured later: the comparator "
         "panel in Section 6.10 includes early- and late-fusion networks, "
         "so the choice is reported against them rather than assumed"],
        ["Patient graph",
         "Fix a k-nearest-neighbour graph on the input features before "
         "training",
         "Learn the graph during training with a straight-through top-k",
         "A graph fixed on input features encodes the similarity the model "
         "is trying to learn, and at pan-cancer scale it mostly encodes "
         "the cohort. Measured later in Section 6.14: removing the learned "
         "patient graph costs little, and it is the most expensive "
         "component in the model, which weakens this decision rather than "
         "supporting it"],
        ["Survival objective",
         "Binarise survival at a fixed horizon and classify",
         "Cox partial likelihood together with a discrete-time hazard head",
         "Binarising discards every patient censored before the horizon, "
         "which at pan-cancer scale is most of them. The pairing gives "
         "both a ranking objective and absolute interval probabilities"],
        ["Cohort confounding",
         "Train per cohort, or include the cohort as a feature",
         "One pan-cancer model with an adversarial disentangling term",
         "Per-cohort models cannot borrow strength and leave the rare "
         "cohorts unmodelled; the cohort as a feature invites the model to "
         "predict its base rate. Measured later in Section 6.14: removing "
         "the disentangling term changes balanced accuracy by less than "
         "the noise floor, so this decision is not supported by the "
         "ablation and is reported as unsupported"],
    ]
    spec_table(doc, n, "The five design decisions, the alternative "
                       "rejected in each case, and the reason. Three "
                       "entries cite evidence measured after the decision "
                       "was taken, and two of those three do not support "
                       "the decision; they are kept in the table in that "
                       "form deliberately.",
               ["Decision", "Alternative", "Chosen", "Reason, and what was "
                                                     "later measured"],
               rows, widths=[0.95, 1.5, 1.45, 2.4], font=8.0)
    P(doc, "The pattern in that table is worth stating rather than leaving "
           "implicit. Two of the five decisions were taken on reasoning "
           "that the project's own later measurements do not support. The "
           "design is reported as it was made, and the evidence is "
           "reported as it came out; a report that quietly reversed the "
           "narrative to match the results would be a worse document and "
           "an examiner would be right to distrust it.")


# --------------------------------------------------------------------------- #
# Chapter 5 - implementation additions (CLO5)
# --------------------------------------------------------------------------- #
def ch5_justification(doc, x, n, A):
    head(doc, "5.2 Justification of the Technology Choices")
    rows = [
        ["PyTorch", "The model, all custom layers and the training loop",
         "Dynamic graphs make the straight-through top-k and the gradient "
         "reversal layer straightforward to express; both are awkward in a "
         "static-graph framework"],
        ["No graph library",
         "Message passing is implemented directly with scatter operations",
         "A dedicated graph library would add a heavy dependency for "
         "operations this model uses in a non-standard, typed form. The "
         "cost of writing them is the non-determinism measured in "
         "Section 6.9"],
        ["scikit-learn", "Classical comparators and preprocessing",
         "The reference implementations of the comparators; using anything "
         "else would invite the objection that the baselines were "
         "hand-rolled and weak"],
        ["scikit-survival, lifelines", "Survival comparators, concordance, "
         "log-rank and Kaplan-Meier",
         "Established implementations of the survival statistics, so that "
         "the metric is not the authors' own interpretation of a formula"],
        ["XGBoost, LightGBM", "Gradient-boosting comparators",
         "On tabular data of this size these are the methods a reviewer "
         "will ask about, and Section 6.10 shows the question was fair"],
        ["pandas, NumPy", "Assembly of the patient matrix and all "
         "numerical work", "Standard, and the merge across 32 studies is a "
         "join-heavy problem that pandas handles directly"],
        ["Matplotlib", "Every figure",
         "Produces deterministic files that can be regenerated from the "
         "exports, which is what the verifier checks"],
        ["python-docx", "This report",
         "The document is built by a script from the run exports, so a "
         "number cannot be edited into it by hand"],
    ]
    spec_table(doc, n, "The technology choices and why each was made. The "
                       "second row is a decision not to use a library, "
                       "which has a measured cost and is listed for that "
                       "reason.",
               ["Technology", "Used for", "Justification"], rows,
               widths=[1.2, 1.9, 3.2], font=8.5)


def ch5_limits(doc, x, n, A):
    head(doc, "5.7 Implementation Limitations")
    R.bullets(doc, [
        "The message-passing implementation uses a parallel scatter-add "
        "whose summation order is not fixed between runs. Floating-point "
        "addition is not associative, so two runs of identical code on "
        "identical data differ slightly. This is measured rather than "
        "assumed: the spread is about 0.01 in balanced accuracy, and "
        "Section 6.9 makes it the yardstick against which small "
        "differences are judged.",
        "One comparator could not be fitted. Random survival forest was "
        "OOM-killed at pan-cancer scale even bounded to two threads and a "
        "depth limit, and because a SIGKILL cannot be caught, each attempt "
        "destroyed the whole comparator panel rather than leaving one "
        "blank row. It is reported as not run.",
        "The headline tables come from a single held-out fold rather than "
        "a fold mean. The export path builds them from the saved primary "
        "fold, and the compute to produce a five-fold summary for both "
        "targets was not available. Section 6.24 treats this as a threat "
        "to validity rather than a footnote.",
        "The ablation ran at a reduced gene count and epoch budget so that "
        "eight cross-validations would finish, and it ran on the primary "
        "target only. Its absolute numbers are therefore not comparable "
        "with the headline, and only the differences between its arms are "
        "interpreted.",
        "Methylation is supported by the loader but was not used, because "
        "the assembled studies do not supply it uniformly across all 32 "
        "cohorts.",
    ])


# --------------------------------------------------------------------------- #
# Chapter 6 - the test plan, and the verdict against the objectives (CLO4)
# --------------------------------------------------------------------------- #
def ch6_testplan(doc, x, n, A):
    R.chapter(doc, "6", "Testing, Experimentation and Validation")
    head(doc, "6.1 Test Plan")
    P(doc, "The plan below was fixed before the results were read, and "
           "every phase in it is reported in this chapter whether its "
           "outcome favoured the proposed model or not. Two phases did not "
           "run at the size they were planned at, and both say so in their "
           "own sections rather than quietly shrinking. The protocol each "
           "phase follows is Section 6.2, the metrics are defined in "
           "Section 6.3 and the statistical procedures in Section 6.4.")
    rows = [
        ["T1", "Dataset assembly and audit",
         "The assembled matrix matches the studies it came from, and class "
         "and event counts are reported before any model is fitted",
         "Section 6.5"],
        ["T2", "Full metric panel on the held-out fold",
         "Every metric the model can produce is reported for both targets, "
         "with none omitted", "Section 6.6"],
        ["T3", "Internal consistency audit",
         "Pooled metrics are re-derived from the per-class tables and must "
         "agree to numerical precision", "Section 6.7"],
        ["T4", "Generalisation gap",
         "Train, validation and test are compared on every metric, "
         "absolutely and as a percentage", "Section 6.8"],
        ["T5", "Noise floor",
         "The pipeline is refitted under a fixed seed to measure how much "
         "it moves when nothing changes", "Section 6.9"],
        ["T6", "Comparator panel on identical folds",
         "More than twenty established methods are fitted on exactly the "
         "same splits and scored identically", "Section 6.10"],
        ["T7", "Paired significance testing",
         "Differences against every comparator are tested with a paired "
         "bootstrap and corrected for multiplicity", "Section 6.12"],
        ["T8", "Clinical-only contrast",
         "A clinical-covariates-only model is fitted on the same folds, to "
         "answer the question the project asks", "Section 6.13"],
        ["T9", "Component ablation",
         "Each component is removed in turn, everything else held fixed",
         "Section 6.14"],
        ["T10", "Label permutation null",
         "The whole pipeline is retrained on shuffled labels; a model that "
         "scores above chance here has a leak", "Section 6.15"],
        ["T11", "Learning curve",
         "The model is refitted on fractions of the training set to ask "
         "whether it is data-limited or architecture-limited",
         "Section 6.16"],
        ["T12", "Per-cohort breakdown",
         "Performance is reported for every cohort separately, not only "
         "pooled", "Section 6.17"],
        ["T13", "Leave-one-cancer-out transfer",
         "Each of the 32 cohorts is held out entirely and the model is "
         "refitted on the remaining 31", "Section 6.18"],
        ["T14", "Attribution analysis",
         "Gene, module and patient-level attributions are produced and "
         "checked against known biology", "Section 6.19"],
        ["T15", "Calibration and uncertainty",
         "Calibration error and predictive entropy are reported alongside "
         "discrimination", "Section 6.20"],
    ]
    spec_table(doc, n, "The test plan. Every row was executed and is "
                       "reported in the section named, including the rows "
                       "whose outcome does not favour the proposed model "
                       "and the two that ran at a reduced size.",
               ["ID", "Phase", "What it establishes", "Reported in"], rows,
               widths=[0.5, 1.5, 3.1, 1.2], font=8.0)
    P(doc, "Two limits on the plan are stated here rather than discovered "
           "later. The permutation null ran at four permutations, which "
           "bounds the smallest p-value it can report at 0.2 however "
           "extreme the observed value is; the evidence from that phase is "
           "therefore the distance between the observed statistic and the "
           "null draws, not a p-value. The ablation ran at a reduced gene "
           "and epoch budget and on the primary target only. Both are "
           "consequences of the compute ceiling that Chapter 9 quantifies.")


def ch6_objectives(doc, x, n, A):
    head(doc, "6.25 Interpretation Against the Objectives")
    P(doc, "Section 1.4 set five objectives. This section takes each in "
           "turn and states what was measured, and whether that "
           "measurement meets the objective. Three are met outright, one "
           "is met with an outcome that does not favour the proposed "
           "model, and one is met with an answer that is genuinely mixed.")
    ss = (A.get("samplesize") or {}).get("test_balanced_accuracy") or {}
    gp = A.get("gap") or {}
    lc = A.get("loco") or {}
    pm = A.get("permutation") or {}
    de = A.get("descriptives") or {}
    rows = [
        ["O1", "Assemble a genuine pan-cancer dataset over a "
               "pre-committed feature space",
         f"{R.fv(de.get('cohorts'), 0)} studies, "
         f"{R.fv(de.get('patients'), 0)} patients and "
         f"{R.fv(de.get('events'), 0)} deaths were assembled over the "
         f"468-gene MSK-IMPACT panel, fixed before any analysis",
         "Met"],
        ["O2", "Design and implement the two-level model",
         f"Implemented and trained end to end at "
         f"{R.fv(x.a('params.trainable_parameters'), 0)} trainable "
         f"parameters, "
         f"{R.fv(x.a('params.parameters_per_patient'), 2)} per training "
         f"patient; every component is ablated in Section 6.14",
         "Met"],
        ["O3", "Evaluate against established comparators on identical "
               "folds with paired tests",
         "More than twenty comparators were fitted on the same folds and "
         "tested with a paired bootstrap under Benjamini-Hochberg "
         "correction. On survival ranking the proposed model is "
         "competitive; on classification it does not beat the strongest "
         "conventional comparator",
         "Met; outcome unfavourable"],
        ["O4", "Audit the pipeline",
         f"Largest generalisation gap {R.fv(gp.get('max_gap'), 4)} on "
         f"{gp.get('max_gap_metric', 'balanced accuracy').replace('_', ' ')}"
         f", mean absolute gap {R.fv(gp.get('mean_abs_gap'), 4)}; the "
         f"permutation null leaves balanced accuracy at "
         f"{R.fv((pm.get('rows') or [{}])[0].get('null_mean'), 4)}, which "
         f"is chance, so no leak is detectable; the learning curve rises "
         f"{R.fv(ss.get('slope_per_doubling'), 4)} per doubling of the "
         f"training set",
         "Met"],
        ["O5", "Quantify what the molecular data adds over clinical "
               "covariates",
         "Measured in Section 6.13 and cross-checked by the ablation in "
         "Section 6.14, where removing the clinical covariates is an "
         "order of magnitude more damaging than removing any "
         "architectural component. The molecular blocks add information "
         "on survival ranking; they do not carry the classification "
         "result",
         "Met; answer mixed"],
    ]
    spec_table(doc, n, "The five objectives of Section 1.4 against what "
                       "was measured. The verdict column is deliberately "
                       "not uniform: an objective is met when the question "
                       "was answered, not when the answer was the one the "
                       "design hoped for.",
               ["ID", "Objective", "What was measured", "Verdict"], rows,
               widths=[0.45, 1.65, 3.1, 1.1], font=8.0)
    P(doc, "One further result belongs here because it bears on every "
           "objective at once. The leave-one-cancer-out experiment in "
           f"Section 6.18 holds out an entire cancer type and refits on "
           f"the remaining 31. The median transfer C-index over the "
           f"{R.fv(lc.get('n_cohorts'), 0)} cohorts is "
           f"{R.fv(lc.get('median'), 4)}, "
           f"{R.fv(lc.get('n_above_half'), 0)} cohorts exceed 0.5 and "
           f"{R.fv(lc.get('n_q_lt_05'), 0)} remain significant after "
           f"false-discovery correction. A model that had learned only to "
           f"recognise cohorts could not do that, and it is the strongest "
           f"single piece of evidence that something transferable was "
           f"learned. The same experiment also produced the unexplained "
           f"classification behaviour documented in Section 6.18.1, which "
           f"is reported as unexplained.")


# --------------------------------------------------------------------------- #
# Chapter 7 additions, and Chapter 8 ethics (CLO6, CLO7, CLO8)
# --------------------------------------------------------------------------- #
def ch7_cultural(doc, x, n, A):
    head(doc, "7.4 Cultural Considerations")
    P(doc, "The cultural question in a pan-cancer model is whose bodies "
           "the data came from. The Cancer Genome Atlas recruited "
           "predominantly in North America and its donors are not an "
           "ancestrally representative sample of the world's population; "
           "European-ancestry donors are substantially over-represented "
           "relative to the global burden of cancer. A model fitted on "
           "that data inherits the imbalance, and the correct statement "
           "about its scope is that it has been shown to work on cohorts "
           "resembling TCGA's, not on humanity.")
    P(doc, "This bears directly on how the per-cohort results of "
           "Section 6.17 should be read. The cohorts that perform best "
           "are, in general, the cohorts with the most patients, and the "
           "cancers that dominate mortality in low- and middle-income "
           "countries are not the cancers best represented here. "
           "Deploying a model trained this way in a different population "
           "without refitting and revalidating would be a scientific "
           "error before it was a cultural one, and the two are not "
           "separable.")
    P(doc, "A second consideration is interpretation. Tissue of origin, "
           "one of the two prediction targets, is a biological category; "
           "it is not an ethnic or social one, and nothing in this work "
           "licenses inference about groups of people from it. Clinical "
           "covariates used here include sex and self-reported race "
           "because they are recorded in the source data and omitting a "
           "recorded covariate does not remove its influence, only the "
           "ability to measure it. No subgroup claim is made from them in "
           "this report, and the attribution analysis of Section 6.19 "
           "reports genes and modules rather than demographic variables.")


def ch7_professional(doc, x, n, A):
    head(doc, "7.5 Professional Responsibilities Arising")
    R.bullets(doc, [
        "To state scope honestly. This is a retrospective study on public "
        "data with no prospective validation. The report says so in the "
        "abstract, in Section 6.24 and here, because a reader who takes a "
        "C-index as evidence of clinical readiness has been misled by the "
        "document, not by their own carelessness.",
        "To report what did not work. Two ablation arms cannot be "
        "separated from noise, the proposed model loses on classification "
        "to a simpler comparator, the calibration of the primary model is "
        "poor, and one transfer result remains unexplained. Each is in "
        "the results chapter with its measurement.",
        "To withdraw a claim when the evidence contradicts it. One "
        "explanation offered in an earlier draft was tested, failed, and "
        "has been removed and recorded as withdrawn rather than quietly "
        "deleted.",
        "To make the work checkable. Every number in this report is "
        "re-derived from the run exports by an automated verifier that "
        "fails on any disagreement, and the repository carries the code, "
        "the exports and the notebook that reproduce them.",
        "To respect the licences and the donors. The data is used within "
        "the terms that govern it, every dependency within its licence, "
        "and no attempt is made at re-identification of any kind.",
    ])


def sustainability_extra(doc, x, n, A):
    """The parts of the sustainability assessment the template asks for.

    The carried-over Section 8.1 covers energy and reproducibility; the
    template also asks for e-waste, long-term maintainability and social
    sustainability, which are added here under the same heading.
    """
    R.rich(doc, [("Resource and energy use. ", True),
                 ("The quantity actually measured is compute time, and "
                  "Section 9.3 reports it: the runs recorded their own "
                  "seconds and those are summed there rather than "
                  "estimated. No power meter was attached to the machine, "
                  "so no figure in watt-hours or kilograms of carbon "
                  "appears in this report. Converting CPU-hours to energy "
                  "requires the power draw and the grid carbon intensity "
                  "of a machine the authors did not have access to, and "
                  "inventing those numbers to print an environmental "
                  "figure would be the same error this project refuses "
                  "everywhere else.", False)])
    R.rich(doc, [("Electronic waste. ", True),
                 ("The project generated none. It ran on shared, "
                  "pre-existing infrastructure, bought no hardware and "
                  "retired none. This is the ordinary situation for a "
                  "software capstone and is stated rather than passed over "
                  "because the template asks for it.", False)])
    R.rich(doc, [("Long-term maintainability. ", True),
                 ("Three properties decide whether this work survives its "
                  "authors. The pipeline is one package with pinned "
                  "dependencies and a single entry point per phase; every "
                  "document is generated from the run exports rather than "
                  "edited, so updating a result updates every document "
                  "that quotes it; and an automated verifier fails if any "
                  "of them drift apart. The main maintenance liability is "
                  "the opposite of exotic: the cBioPortal API's schema can "
                  "change, and the fetch script is the part most likely to "
                  "need attention first.", False)])
    R.rich(doc, [("Social sustainability. ", True),
                 ("A prognostic model built on a population that "
                  "over-represents one ancestry, as Section 7.4 describes, "
                  "is not socially sustainable if it is deployed as "
                  "though it were universal; its benefits would accrue to "
                  "the populations already best served by research. The "
                  "sustainable form of this work is as an auditable "
                  "method that others can refit on their own cohorts, "
                  "which is why the repository carries the pipeline and "
                  "the verification rather than a trained model as a "
                  "product.", False)])


def ch8_ethics(doc, x, n, A):
    head(doc, "8.2 Ethical and Professional Considerations")
    R.rich(doc, [("Data privacy. ", True),
                 ("The analysis uses only de-identified public data "
                  "redistributed by the cBioPortal API under the terms "
                  "that govern TCGA. No patient identifier, no date of "
                  "birth and no institutional record was accessed, and no "
                  "linkage to any other dataset was attempted. Genomic "
                  "data is in principle re-identifiable given an external "
                  "reference, which is why the data is used as supplied "
                  "and is neither redistributed by this project nor "
                  "committed to the repository; the repository carries the "
                  "script that fetches it, not the data itself.", False)])
    R.rich(doc, [("Intellectual property and licensing. ", True),
                 ("Every dependency is open-source and is used within its "
                  "licence. The MSK-IMPACT panel is a published gene list "
                  "used as a published gene list. The code written for "
                  "this project is the authors' own and is released with "
                  "the report; where an algorithm follows a published "
                  "method, that method is cited at the point of use rather "
                  "than only in the bibliography.", False)])
    R.rich(doc, [("Originality. ", True),
                 ("The declaration at the front of this report states the "
                  "position and Appendix B carries the similarity report. "
                  "The stronger guarantee is structural: this document is "
                  "generated by a script from the run exports, so its "
                  "numbers cannot have been copied from anywhere, and the "
                  "prose is the authors' own.", False)])
    R.rich(doc, [("Professional codes. ", True),
                 ("The obligations of the ACM/IEEE Software Engineering "
                  "Code of Ethics that bite hardest here are the ones "
                  "about honesty in claims and about the public interest. "
                  "In a medical application they are not abstract: an "
                  "overstated prognostic model does harm by being "
                  "believed. The practical expression of that obligation "
                  "in this project is the refusal to report any number "
                  "that a run did not produce, and the explicit reporting "
                  "of every phase that did not run at the size it was "
                  "planned at.", False)])
    R.rich(doc, [("Misuse. ", True),
                 ("The foreseeable misuse of a model like this is "
                  "actuarial rather than clinical: using a risk score to "
                  "price insurance, to triage access, or to justify "
                  "withholding treatment. Nothing in this report should be "
                  "read as supporting such a use, and the model's measured "
                  "calibration error alone disqualifies its outputs from "
                  "being treated as probabilities about a person.",
                  False)])


# --------------------------------------------------------------------------- #
# Chapter 9 - project management and cost (CLO11)
# --------------------------------------------------------------------------- #
def _git(*args) -> str:
    try:
        return subprocess.run(["git"] + list(args), cwd=ROOT,
                              capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception:
        return ""


def repo_facts() -> dict:
    """Facts about how the work actually proceeded, read from the repository.

    The schedule in Section 9.2 is measured, not remembered: the dates are
    the dates of the commits that did the work.
    """
    days = {}
    for line in _git("log", "--format=%ad", "--date=short").splitlines():
        days[line] = days.get(line, 0) + 1
    out = {"commits": sum(days.values()), "days": days,
           "first": min(days) if days else None,
           "last": max(days) if days else None,
           "files": len([l for l in _git("ls-files").splitlines() if l])}
    return out


def _seconds(obj) -> float:
    """Every 'seconds' a run export recorded, summed."""
    total = 0.0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "seconds":
                if isinstance(v, (int, float)):
                    total += float(v)
                elif isinstance(v, dict) and "mean" in v and "n" in v:
                    total += float(v["mean"]) * float(v["n"])
                elif isinstance(v, list):
                    total += sum(z for z in v if isinstance(z, (int, float)))
            else:
                total += _seconds(v)
    elif isinstance(obj, list):
        for v in obj:
            total += _seconds(v)
    return total


def measured_compute(dirs) -> List[Tuple[str, float]]:
    import glob
    out = []
    for d in dirs:
        s = 0.0
        for p in glob.glob(os.path.join(ROOT, d, "*.json")):
            try:
                with open(p) as fh:
                    s += _seconds(json.load(fh))
            except Exception:
                pass
        out.append((d, s))
    return out


def ch9(doc, x, n, A, runs, runs_stage):
    R.chapter(doc, "9", "Project Management and Cost Analysis")
    facts = repo_facts()

    head(doc, "9.1 Work Breakdown Structure")
    P(doc, "The work divided into eight packages. The deliverable column "
           "names the artefact that exists at the end of each, which is "
           "how completion was judged; a package with no artefact was not "
           "counted as done.")
    rows = [
        ["WP1", "Data acquisition",
         "Fetch every TCGA PanCancer Atlas study from the cBioPortal API "
         "over the pre-committed panel",
         "Per-study raw exports"],
        ["WP2", "Data assembly",
         "Merge the studies into one patient-level matrix with a shared "
         "feature space and attached survival", "The assembled dataset"],
        ["WP3", "Model implementation",
         "The graph construction, the two-level architecture, the "
         "objective and the training loop", "The model package and tests"],
        ["WP4", "Comparator panel",
         "Fit every established comparator on identical folds",
         "The comparator result files"],
        ["WP5", "Evaluation and audit",
         "Metric panel, paired tests, gap analysis, noise floor, "
         "permutation null, ablation, learning curve, transfer",
         "The exported tables and figures"],
        ["WP6", "Interpretation",
         "Gene, module and patient-level attribution",
         "The attribution exports"],
        ["WP7", "Reporting",
         "This report, the executable notebook and the standalone script, "
         "each generated from the exports", "The documents"],
        ["WP8", "Verification",
         "An automated check that every number in every document matches "
         "the run exports", "The verifier and its passing output"],
    ]
    spec_table(doc, n, "Work breakdown structure. WP8 was added during the "
                       "project rather than planned at the start, for the "
                       "reason given in Section 9.4.",
               ["ID", "Package", "Content", "Deliverable"], rows,
               widths=[0.5, 1.2, 3.3, 1.3], font=8.5)

    head(doc, "9.2 Schedule: Planned Against Actual")
    P(doc, "The planned column below is the order and intended size of "
           "each phase as written into scripts/run_pan.sh before any of "
           "them ran; that file states the intended fold counts and "
           "permutation counts and orders the phases by value per minute. "
           "A dated Gantt baseline was not preserved in the repository, so "
           "the planned column records intended scope rather than intended "
           "dates, and the actual column records what ran and at what "
           "size. Reporting it this way is less flattering than drawing a "
           "Gantt chart after the fact, and it is what the evidence "
           "supports.")
    rows = [
        ["Baseline panels", "Five folds per comparator",
         "One fold per comparator", "Reduced to leave compute for the "
         "model's own cross-validation"],
        ["Cross-validation", "Five folds, both targets",
         "Ran; headline tables built from the saved primary fold",
         "The export path builds from one fold; Section 6.24 records it"],
        ["Diagnostics and paired tests", "Both targets", "Both targets",
         "As planned"],
        ["Permutation null", "Enough permutations for a usable p-value",
         "Four permutations", "Bounds the smallest reportable p at 0.2; "
         "the evidence is the distance from the null, not the p-value"],
        ["Ablation", "Eight arms, both targets",
         "Eight arms, primary target only, reduced genes and epochs",
         "The second target has no ablation at all"],
        ["Leave-one-cancer-out", "All 32 cohorts, both targets",
         "All 32 cohorts, primary target",
         "Ran last by design, on the assumption it might not finish"],
        ["Random survival forest", "Fitted with the panel", "Not run",
         "OOM-killed at pan-cancer scale; reported as not run"],
    ]
    spec_table(doc, n, "Planned scope against executed scope, phase by "
                       "phase. Four of the seven phases ran smaller than "
                       "planned and one did not run at all; each is "
                       "reported in the results chapter at the size it "
                       "actually ran.",
               ["Phase", "Planned", "Actual", "Why it differs"], rows,
               widths=[1.35, 1.5, 1.6, 1.85], font=8.0)
    if facts.get("days"):
        P(doc, f"The calendar record is the repository's own: "
               f"{facts['commits']} commits between {facts['first']} and "
               f"{facts['last']}, over {len(facts['days'])} active days, "
               f"across {facts['files']} tracked files. The distribution is "
               f"uneven because the long experimental runs occupy days on "
               f"which little is committed, which is itself a fact about "
               f"how a compute-bound project proceeds.")
        rows = [[d, str(c)] for d, c in sorted(facts["days"].items())]
        spec_table(doc, n, "Commits per active day, taken from the "
                           "repository history. This is the actual "
                           "schedule in the only form that was recorded "
                           "contemporaneously.",
                   ["Date", "Commits"], rows, widths=[1.6, 1.0], font=9.0)

    head(doc, "9.3 Cost Estimation and Budget")
    P(doc, "The monetary cost of this project was zero: the data is "
           "public, every library is open-source and the compute was "
           "provided. The cost that was actually incurred is compute time, "
           "and it was measured rather than estimated, because the runs "
           "recorded their own seconds.")
    comp = measured_compute([runs, runs_stage, "runs_notebook"])
    total = sum(s for _, s in comp)
    # A seconds count is a count, so it is printed as one. The report
    # builder's formatter switches to scientific notation above 1e5, which
    # is right for a metric and wrong for "104 224 seconds".
    def secs(v):
        return f"{v:,.0f}"

    rows = [[d, secs(s), R.fv(s / 3600.0, 2)] for d, s in comp]
    rows.append(["Total recorded", secs(total), R.fv(total / 3600.0, 2)])
    spec_table(doc, n, "Compute actually consumed, summed from the "
                       "'seconds' fields the runs themselves wrote. The "
                       "second target's exports do not record per-fit "
                       "timings, so its share is absent rather than "
                       "estimated; the true total is therefore larger than "
                       "the figure below and this table is a lower bound.",
               ["Run directory", "Seconds recorded", "Hours"], rows,
               widths=[2.2, 1.6, 1.2], font=9.0)
    P(doc, "The unit cost behind that total was measured before the "
           "schedule was written: one epoch over 5 841 training patients "
           "at 200 genes took 137.9 s, which puts a 20-epoch fit at 35 to "
           "46 minutes. Every sizing decision in Section 9.2 follows from "
           "that number. A reader who wants a monetary figure can multiply "
           "the hours above by whatever their own CPU-hour rate is; this "
           "report does not invent a rate in order to print a currency "
           "symbol.")
    P(doc, "The human cost is the other half of the budget and it is not "
           "recoverable from the artefacts, so it is not tabulated here. "
           "Appendix A carries the contribution statements, which are the "
           "place where that accounting belongs.")

    head(doc, "9.4 Risk Management")
    P(doc, "The register below is written after the fact and is honest "
           "about which risks actually materialised. Five of the eight "
           "did. Two of those five were risks to the integrity of the "
           "reporting rather than to the computation, and they are the "
           "ones worth an examiner's attention.")
    rows = [
        ["R1", "Container rebuilt roughly every 45 minutes, losing "
               "in-flight work", "High", "Materialised repeatedly",
         "Every phase made restartable: phase markers, per-fold "
         "checkpoints and epoch-level resume. A four-hour phase now loses "
         "at most one fit"],
        ["R2", "A comparator cannot be fitted at pan-cancer scale",
         "Medium", "Materialised",
         "Random survival forest was OOM-killed; because SIGKILL cannot be "
         "caught it destroyed the whole panel each time. Isolated, then "
         "reported as not run"],
        ["R3", "Compute ceiling forces reduced experiments", "High",
         "Materialised",
         "Phases ordered by value per minute; the reduced phases are "
         "reported at the size they ran and their absolute numbers are "
         "never compared with the headline"],
        ["R4", "Label leakage through feature selection", "High",
         "Did not materialise",
         "Feature space pre-committed to a clinical panel; preprocessing "
         "fitted inside the training fold; a permutation null in "
         "Section 6.15 would have exposed a breach and did not"],
        ["R5", "Non-determinism mistaken for an effect", "Medium",
         "Materialised as a measurement problem",
         "The pipeline was refitted under a fixed seed to measure the "
         "spread; the resulting floor is used to judge every small "
         "difference in Section 6.14"],
        ["R6", "Headline numbers rest on a single fold", "Medium",
         "Materialised", "Disclosed in Section 6.24 and in every document; "
         "the verifier fails if any document claims a multi-fold summary "
         "that does not exist"],
        ["R7", "Documents drift away from the results they describe",
         "High", "Materialised",
         "The notebook and the report were found to report different runs. "
         "Fixed by making the notebook read the manuscript exports and "
         "self-check, and by adding WP8, an automated verifier that fails "
         "on any disagreement"],
        ["R8", "A claim outruns its evidence", "High", "Materialised",
         "An explanation offered for the transfer behaviour was tested and "
         "falsified. It was withdrawn in the text rather than deleted, and "
         "an automated guard now fails the build if the retracted "
         "statement reappears without its retraction"],
    ]
    spec_table(doc, n, "Risk register, with the outcome of each rather "
                       "than its forecast. R7 and R8 are risks to the "
                       "honesty of the reporting; both materialised, both "
                       "were corrected, and the correction in each case "
                       "was an automated check rather than a promise to be "
                       "careful.",
               ["ID", "Risk", "Impact", "Outcome", "Response"], rows,
               widths=[0.4, 1.5, 0.6, 1.1, 2.7], font=7.5)


# --------------------------------------------------------------------------- #
# Chapter 10 - reflective statement (CLO12)
# --------------------------------------------------------------------------- #
def ch10_reflection(doc, x, n, A):
    head(doc, "10.4 Reflective Statement")
    to_fill(doc, "A reflective statement is a personal account and the "
                 "examiner expects the team's own words. What follows is a "
                 "factual record of the knowledge and skills this project "
                 "demanded, written so that it can be kept, cut or "
                 "rewritten; the personal reflection should be added to it "
                 "by each author.")
    R.rich(doc, [("New technical knowledge. ", True),
                 ("The project required relational graph attention, "
                  "attention-based pooling, differentiable top-k selection "
                  "through a straight-through estimator, gradient reversal "
                  "for adversarial disentanglement, the Cox partial "
                  "likelihood and discrete-time hazard modelling. None of "
                  "these was covered in prior coursework and each had to "
                  "be read from the primary literature and implemented "
                  "rather than imported.", False)])
    R.rich(doc, [("Statistical judgement. ", True),
                 ("The largest change in understanding over the project "
                  "was about evidence rather than about models. Comparing "
                  "twenty methods on two metrics produces significant "
                  "differences by chance; a difference smaller than a "
                  "pipeline's own run-to-run spread is not a finding; a "
                  "p-value from four permutations cannot go below 0.2 "
                  "however extreme the statistic. Each of these was "
                  "learned by running into it.", False)])
    R.rich(doc, [("Engineering under constraint. ", True),
                 ("A container rebuilt every forty-five minutes makes "
                  "restartability a correctness property rather than a "
                  "convenience. Designing every phase to resume, and "
                  "ordering the schedule by value per minute against a "
                  "measured cost model, is a skill the project would not "
                  "have developed with unlimited compute.", False)])
    R.rich(doc, [("Research integrity, learned the hard way. ", True),
                 ("Two failures of reporting occurred in this project and "
                  "both were caught internally. The documents came to "
                  "describe different runs, and an explanation was "
                  "asserted that the data later falsified. The lesson is "
                  "not that more care was needed; it is that care does not "
                  "scale and a check that runs automatically does. The "
                  "verifier described in Appendix C exists because of "
                  "those two failures, and writing it changed how the team "
                  "thinks about what a result is.", False)])


# --------------------------------------------------------------------------- #
# Appendices
# --------------------------------------------------------------------------- #
def appendix_heading(doc, letter: str, title: str) -> None:
    """A chapter-style opening that says Appendix A rather than Chapter A."""
    R.TOC_ENTRIES.append((1, f"Appendix {letter}: {title}", title))
    head = R.para(doc, f"Appendix {letter}", size=18, bold=True,
                  align="left", space_after=4, color=R.BLACK)
    R.para(doc, title, size=16, bold=True, align="right", space_after=14,
           style="Heading 1", color=R.BLACK)
    head.paragraph_format.page_break_before = True


def appendix_a(doc, x, n):
    appendix_heading(doc, "A", "Logbook, Contributions and Peer Evaluation")
    P(doc, "This appendix carries the record of how the team worked. Its "
           "content is a matter of fact about people and meetings, which "
           "no script can supply; the structure below is the structure the "
           "department asks for and the entries are the team's to write.")
    head(doc, "A.1 Meeting Logbook and Minutes")
    to_fill(doc, "One row per supervisory meeting, with the date, who "
                 "attended, what was decided and what each member "
                 "undertook to do next. The repository's commit history, "
                 "tabulated in Section 9.2, gives the dates on which work "
                 "was actually done and is a useful cross-check when "
                 "filling this in.")
    spec_table(doc, n, "Meeting logbook. Fill one row per meeting.",
               ["Date", "Attendees", "Agenda and decisions",
                "Actions agreed"],
               [["", "", "", ""] for _ in range(8)],
               widths=[0.9, 1.3, 2.3, 1.9], font=9.0)
    head(doc, "A.2 Individual Contribution Statements")
    to_fill(doc, "A short signed statement from each author describing "
                 "what they personally did, mapped to the work packages "
                 "of Section 9.1. The work packages are the right "
                 "vocabulary here because each has a deliverable that "
                 "exists in the repository.")
    for name, sid in R.AUTHORS:
        R.para(doc, f"{name}  ({sid})", size=11, bold=True, align="left",
               space_after=4)
        R.para(doc, "Work packages: " + "_" * 52, align="left",
               space_after=4)
        R.para(doc, "Contribution: " + "_" * 54, align="left",
               space_after=4)
        R.para(doc, "_" * 70, align="left", space_after=4)
        R.para(doc, "Signature: " + "_" * 30 + "    Date: " + "_" * 14,
               align="left", space_after=14)
    head(doc, "A.3 Peer Evaluation")
    to_fill(doc, "The department's peer evaluation form, completed by "
                 "each member for every other member.")
    spec_table(doc, n, "Peer evaluation matrix. Each author rates each "
                       "other author on the department's scale.",
               ["Evaluator"] + [nm.split()[0] for nm, _ in R.AUTHORS],
               [[nm] + ["" for _ in R.AUTHORS] for nm, _ in R.AUTHORS],
               widths=[1.8] + [1.1] * len(R.AUTHORS), font=9.0)


def appendix_b(doc, x, n):
    appendix_heading(doc, "B", "Similarity Report")
    to_fill(doc, "The similarity (plagiarism) report produced by the "
                 "department's checking service, inserted here in full "
                 "with its overall similarity index and the summary of "
                 "matched sources. It cannot be generated by this project "
                 "and is deliberately not simulated: an examiner verifies "
                 "it against the service's own record, and a fabricated "
                 "page would be detected immediately and would be "
                 "misconduct.")
    R.bullets(doc, [
        "Submit the complete report, including this appendix's "
        "placeholder page, to the department's similarity service.",
        "Insert the service's cover page here, showing the overall "
        "similarity index and the date.",
        "Attach the matched-sources summary. Matches against this team's "
        "own repository and against the authors' earlier submissions of "
        "the same project are expected; matches elsewhere should be "
        "checked against the References.",
    ])
    P(doc, "One structural point is worth stating for the reader of that "
           "report. Every quantitative passage in this document is "
           "generated by a script from the run exports rather than typed, "
           "so where a similarity service matches a table it is matching "
           "this project's own output, which is reproduced identically in "
           "the notebook and the exported CSV files in the repository.")


def appendix_c(doc, x, n, runs):
    appendix_heading(doc, "C", "User Manual, Repository and Additional Data")
    head(doc, "C.1 Repository")
    url = _git("config", "--get", "remote.origin.url") or ""
    url = re.sub(r"^git@github\.com:", "https://github.com/", url)
    url = re.sub(r"\.git$", "", url)
    P(doc, "The complete source, the run exports every number in this "
           "report is built from, the executed notebook and the "
           "verification script are in the project repository"
           + (f": {url}." if url else "."))
    head(doc, "C.2 User Manual")
    P(doc, "The pipeline runs on CPU and needs no specialised hardware. "
           "Each command below is the one the project itself used; the "
           "order matters only in that data must be fetched before "
           "anything is fitted.")
    rows = [
        ["Install", "pip install -r requirements.txt",
         "Python 3.10 or later; no GPU required"],
        ["Fetch the data", "python scripts/fetch_cbioportal_api.py",
         "Downloads every TCGA PanCancer Atlas study over the "
         "pre-committed panel; the data is not redistributed in the "
         "repository"],
        ["Run the schedule", "bash scripts/run_pan.sh",
         "Every phase, ordered by value per minute, restart-safe. "
         "Re-running it skips completed phases"],
        ["Export the tables", "python scripts/export_tables.py",
         "Writes every CSV the report and the notebook read"],
        ["Draw the figures", "python scripts/make_figures.py",
         "Regenerates every figure from the exports"],
        ["Build this report", "python scripts/build_capstone_report.py",
         "Generates this document from the exports; no number is typed "
         "into it"],
        ["Build the ablation study",
         "python scripts/build_ablation_study.py",
         "The standalone ablation study and its tables and figures"],
        ["Verify everything", "python scripts/verify_consistency.py",
         "Re-derives every number in every document from the run exports "
         "and exits non-zero on any disagreement"],
        ["Run the notebook", "python scripts/execute_notebook.py",
         "Executes the notebook end to end; its Section 2 prints the "
         "manuscript tables and checks them against the payload"],
    ]
    spec_table(doc, n, "The user manual: every command needed to "
                       "reproduce this report from nothing.",
               ["Step", "Command", "What it does"], rows,
               widths=[1.1, 2.2, 3.0], font=8.5)
    head(doc, "C.3 How the Numbers in This Report Are Checked")
    P(doc, "This document is generated, not written around a set of "
           "results. Every quantity in it is read from a file that a run "
           "wrote, and an automated verifier re-derives them "
           "independently: it re-computes the pooled metrics from the "
           "per-class tables, recomputes the multiplicity correction, "
           "resolves every cross-reference in the document, checks that "
           "the executed notebook prints the same numbers as the report, "
           "and fails if a claim this project has retracted reappears "
           "without its retraction. It exits non-zero on any "
           "disagreement, so a report that contradicts its own exports "
           "cannot be built silently.")
    head(doc, "C.4 Additional Data and Design Details")
    # The carried-over appendix numbers its own sections A.1, A.2 ... and
    # labels its tables Table A1 ...; in this structure Appendix A is the
    # logbook, so both are relabelled to C as they are emitted.
    with shimmed(), no_chapter(), relabel("A", "C"):
        R.appendix(doc, x, n, runs)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def assemble(a, x, toc=None, lof=None, lot=None, out=None):
    """Render the whole report once; return the headings and the captions."""
    from docx import Document

    del R.TOC_ENTRIES[:]
    del CAPTIONS[:]
    n = R.N()
    A, S = x.analysis, x.analysis_stage
    doc = Document()
    R.page_setup(doc)
    R.footer_page_of(doc)

    # ---- front matter -------------------------------------------------- #
    R.title_page(doc, a.logo, a.date)
    declaration(doc, a.date)
    certificate(doc, a.date)
    abstract(doc, x, A, S)
    acknowledgements(doc)
    R.contents(doc, toc)
    figs = [(l, t) for l, t in (lof or []) if l.startswith("Figure")]
    tabs = [(l, t) for l, t in (lot or []) if l.startswith("Table")]
    list_of(doc, "List of Figures", figs, a.measured)
    list_of(doc, "List of Tables", tabs, a.measured)
    R.abbreviations(doc)

    # ---- 1. Introduction ------------------------------------------------ #
    R.chapter(doc, "1", "Introduction", first=True)
    with shimmed():
        R.ch1_background(doc, x, n)
    ch1_motivation(doc, x, n, A)
    with shimmed():
        R.ch1_problem(doc, x, n)
        R.ch1_objectives(doc, x, n)
    ch1_scope(doc, x, n, A)
    ch1_organization(doc, x, n, A)

    # ---- 2. Background and literature ----------------------------------- #
    ch2_theory(doc, x, n, A)
    with shimmed(), no_chapter():
        R.ch3(doc, x, n)

    # ---- 3. Requirements ------------------------------------------------- #
    R.chapter(doc, "3", "Requirement Analysis and Specification")
    with shimmed(), no_chapter():
        R.ch2(doc, x, n)
    ch3_functional(doc, x, n, A)
    ch3_nonfunctional(doc, x, n, A)
    ch3_feasibility(doc, x, n, A)

    # ---- 4. System design ------------------------------------------------ #
    ch4_alternatives(doc, x, n, A)
    with shimmed():
        R.ch4_graph(doc, x, n, A, a.figures)
        R.ch4_architecture(doc, x, n, A, a.figures)
        R.ch4_objective(doc, x, n, A, a.figures)
        R.ch4_maths(doc, x, n, A, a.figures)

    # ---- 5. Implementation ----------------------------------------------- #
    R.chapter(doc, "5", "Implementation")
    with shimmed():
        R.ch5_environment(doc, x, n)
    ch5_justification(doc, x, n, A)
    with shimmed():
        R.ch4_dataset(doc, x, n, A, a.figures)
        R.ch4_preprocessing(doc, x, n, A, a.figures)
        R.ch5_hyperparameters(doc, x, n)
        R.ch5_scale(doc, x, n)
    ch5_limits(doc, x, n, A)

    # ---- 6. Testing, experimentation and validation ---------------------- #
    ch6_testplan(doc, x, n, A)
    with shimmed():
        R.ch4_protocol(doc, x, n, A, a.figures)
        R.ch5_metrics(doc, x, n)
        R.ch5_statistics(doc, x, n)
    with shimmed(), no_chapter():
        R.ch6_preamble(doc, x, n, A, a.figures)
    with shimmed():
        R.ch6_dataset(doc, x, n, A, a.figures)
        R.ch6_panel(doc, x, n, A, S)
        R.ch6_consistency(doc, x, n, A, S)
        R.ch6_gap(doc, x, n, A, a.figures)
        R.ch6_compare(doc, x, n, A, a.runs, a.figures)
        R.ch6_paired(doc, x, n, A)
        R.ch6_gain(doc, x, n, A, S)
        R.ch6_ablation(doc, x, n, A, a.figures)
    ch6_ablation_full(doc, x, n, A, a.runs, a.figures)
    with shimmed():
        R.ch6_permutation(doc, x, n, A)
        R.ch6_samplesize(doc, x, n, A, a.figures)
        R.ch6_percohort(doc, x, n, A)
        R.ch6_loco(doc, x, n, A, a.figures)
        R.ch6_interpret(doc, x, n, A, a.runs, a.figures)
        R.ch6_uncertainty(doc, x, n, A, S, a.figures)
        R.ch6_cost(doc, x, n, A, S)
        R.ch6_stage(doc, x, n, S, a.runs_stage)
        R.ch6_discussion(doc, x, n, A, S)
    ch6_objectives(doc, x, n, A)

    # ---- 7. Impact -------------------------------------------------------- #
    R.chapter(doc, "7", "Societal, Health, Safety, Legal and Cultural "
                        "Impact Assessment")
    with shimmed(), no_chapter():
        R.ch7_impact(doc, x, n, A)
    ch7_cultural(doc, x, n, A)
    ch7_professional(doc, x, n, A)

    # ---- 8. Sustainability and ethics ------------------------------------ #
    R.chapter(doc, "8", "Sustainability and Ethics")
    with shimmed():
        R.ch7_sustainability(doc, x, n, A)
    sustainability_extra(doc, x, n, A)
    ch8_ethics(doc, x, n, A)

    # ---- 9. Project management ------------------------------------------- #
    ch9(doc, x, n, A, a.runs, a.runs_stage)

    # ---- 10. Conclusion --------------------------------------------------- #
    R.chapter(doc, "10", "Conclusion and Future Work")
    with shimmed(), no_chapter():
        R.ch8(doc, x, n, A)
    ch10_reflection(doc, x, n, A)

    # ---- back matter ------------------------------------------------------ #
    R.references(doc)
    appendix_a(doc, x, n)
    appendix_b(doc, x, n)
    appendix_c(doc, x, n, a.runs)

    target = out or a.out
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    doc.save(target)
    return list(R.TOC_ENTRIES), list(CAPTIONS)


# --------------------------------------------------------------------------- #
# Cross-reference check
# --------------------------------------------------------------------------- #
def check_refs(docx_path: str) -> int:
    """List every cross-reference in the built document and resolve it."""
    import zipfile
    import html as _html
    xml = zipfile.ZipFile(docx_path).read("word/document.xml").decode(
        "utf8", "ignore")
    text = _html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", xml)))
    headings = set()
    for line in text.split("\n"):
        # A heading is "6.14 Title": a chapter number in range, then a word
        # that starts with a capital. Without the second condition a table
        # cell reading "0.5772 \u00b1 0.0057" is counted as a heading, which
        # inflates the set a reference is checked against and can hide a
        # genuinely broken one.
        m = re.match(r"\s*((?:[1-9]|10)\.\d+(?:\.\d+)?)\s+[A-Z]", line)
        if m:
            headings.add(m.group(1))
        m = re.match(r"\s*(?:Chapter|Appendix)\s+(\S+)", line.strip())
        if m:
            headings.add("ch" + m.group(1).rstrip(":"))
    bad = []
    seen = 0
    for m in _SEC_RUN.finditer(text):
        for num in re.findall(r"\d+\.\d+(?:\.\d+)?", m.group(2)):
            seen += 1
            if num not in headings:
                bad.append(num)
    for m in _CH_RUN.finditer(text):
        seen += 1
        if "ch" + m.group(2) not in headings:
            bad.append("Chapter " + m.group(2))
    print(f"{seen} cross-references checked against "
          f"{len([h for h in headings if not h.startswith('ch')])} numbered "
          f"headings")
    if bad:
        from collections import Counter
        print("UNRESOLVED:")
        for ref, k in sorted(Counter(bad).items()):
            print(f"  {ref}  x{k}")
        return 1
    print("every cross-reference resolves to a heading in the document")
    return 0


def measure(docx_path: str, probe_groups, workdir: str):
    """Page number of each heading and caption, measured from a rendering.

    The builder this file reuses starts looking on page 3, which was right
    when the front matter was a title page and a contents. Here the front
    matter runs to several pages and the contents itself lists every
    heading, so a search that starts too early finds each heading in the
    contents and reports the contents' own page number for all of them.
    The body is therefore located first, by the last page carrying the
    abbreviations list, and the sequential match begins after it.
    """
    import shutil
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None
    try:
        import pypdf
    except ImportError:
        return None
    os.makedirs(workdir, exist_ok=True)
    r = subprocess.run([soffice, "--headless", "--convert-to", "pdf",
                        "--outdir", workdir, docx_path],
                       capture_output=True, text=True, timeout=1800)
    pdf = os.path.join(workdir, os.path.basename(docx_path)[:-5] + ".pdf")
    if r.returncode != 0 or not os.path.isfile(pdf):
        return None
    pages = [R._squash(pg.extract_text() or "")
             for pg in pypdf.PdfReader(pdf).pages]
    start = 0
    for i, text in enumerate(pages):
        if R._squash("Abbreviations") in text:
            start = i
    # Each group is matched with its own cursor. Sharing one cursor across
    # groups leaves it at the last heading, on the final page, so every
    # caption looked for afterwards is searched for only in the pages after
    # it and none is ever found.
    groups = []
    for probes in probe_groups:
        out, cursor = [], start
        for level, text, find in probes:
            # A long caption can straddle a page break, and then no single
            # page contains the whole of it. Matching on the opening of the
            # caption finds the page it starts on, which is the page number
            # a reader wants.
            needle = R._squash(find)[:70]
            page = None
            for i in range(cursor, len(pages)):
                if needle and needle in pages[i]:
                    page, cursor = i + 1, i
                    break
            out.append((level, text, page))
        groups.append(out)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--payload",
                    default="deliverables/manuscript_payload.json")
    ap.add_argument("--runs", default="runs_pan_cohort")
    ap.add_argument("--runs-stage", dest="runs_stage",
                    default="runs_pan_stage")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--logo", default="assets/ewu_logo.png")
    ap.add_argument("--date", default="27 November 2026")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out",
                    default="deliverables/CSE400B-Capstone-Report.docx")
    ap.add_argument("--check-refs", action="store_true",
                    help="only check the cross-references of an existing "
                         "build and exit")
    a = ap.parse_args()
    a.measured = None

    if a.check_refs:
        return check_refs(a.out)

    with open(a.payload) as fh:
        payload = json.load(fh)
    x = R.F(payload)
    R.load_aux(x, a.runs)
    import report_analysis as RA
    x.analysis = RA.analyse(a.runs)
    x.analysis_stage = RA.analyse(a.runs_stage)

    work = a.workdir or os.path.join(os.path.dirname(a.out) or ".", "_toc")

    # Pass 1 harvests the headings and the captions; pass 2 lays out the
    # same contents and lists with placeholder numbers so that it paginates
    # exactly as the final pass will; pass 3 writes the measured numbers.
    headings, captions = assemble(a, x, out=os.path.join(work, "p1.docx"))
    placeholder = [(lv, tx, None) for lv, tx, _ in headings]
    assemble(a, x, toc=placeholder, lof=captions, lot=captions,
             out=os.path.join(work, "p2.docx"))
    caption_probes = [(2, lbl + " " + txt, lbl + " " + txt)
                      for lbl, txt in captions]
    measured = measure(os.path.join(work, "p2.docx"),
                       [headings, caption_probes], work)
    if measured is None:
        print("no PDF renderer available: the contents is written as a Word "
              "field (Ctrl+A then F9 in Word builds it) and the lists of "
              "figures and tables carry no page numbers")
        assemble(a, x, lof=captions, lot=captions)
    else:
        head_pages, a.measured = measured
        assemble(a, x, toc=head_pages, lof=captions, lot=captions)
        located = len([p for _, _, p in head_pages if p is not None])
        print(f"contents built from a measured rendering: {located} of "
              f"{len(head_pages)} headings located")
    print(f"wrote {a.out}")
    if x.missing:
        print("values the payload did not supply (printed as "
              f"'{R.NOT_RUN}' in the document):")
        for m in sorted(x.missing):
            print("  -", m)
    else:
        print("every value in the document came from the payload or a run "
              "artefact")
    return check_refs(a.out)




# --------------------------------------------------------------------------- #
# Chapter 6 - the rest of the ablation (CLO4)
# --------------------------------------------------------------------------- #
SHORT_ARM = {
    # Column headings for the wide ablation matrix. The run's own names are
    # "no_clinical_residual" and the like, which wrap over three lines in a
    # nine-column table; the minus sign says the same thing in one.
    "no_clinical": "\u2212clinical",
    "no_clinical_residual": "\u2212clin. resid.",
    "no_gene_graph": "\u2212gene graph",
    "no_module_pool": "\u2212module pool",
    "no_patient_graph": "\u2212patient graph",
    "no_disentangle": "\u2212disentangle",
    "no_contrast": "\u2212contrast",
}


def ch6_ablation_full(doc, x, n, A, runs, figdir):
    """The ablation beyond its headline table.

    The carried-over Section 6.14 reports balanced accuracy against two
    yardsticks, which is what the earlier structure had room for. The
    ablation run recorded 27 metrics for all eight arms, so most of what
    was measured was never shown. These subsections report the rest, and
    they call scripts/build_ablation_study.py for every derived quantity,
    so this chapter and the standalone study cannot disagree.
    """
    import build_ablation_study as BA

    tag = os.path.basename(runs).replace("runs_pan_", "")
    try:
        summ, src = BA.load(runs, tag)
    except FileNotFoundError:
        head(doc, "6.14.1 The Rest of the Ablation")
        P(doc, "The ablation phase did not run for this target, so there "
               "is nothing further to report.", italic=True)
        return

    E = {arm: {m: BA.effect(summ, arm, m) for m in
               BA.CLASSIFICATION + BA.SURVIVAL + BA.CALIBRATION}
         for arm, _, _ in BA.ARMS}
    lab = {arm: l for arm, l, _ in BA.ARMS}

    # ---- 6.14.1 the full matrix ------------------------------------------ #
    head(doc, "6.14.1 Every Arm Against Every Metric")
    P(doc, "The table below is the whole of what the ablation measured: "
           "eight arms, each metric the pipeline produces, mean over the "
           "folds with the fold spread beside it. The headline table above "
           "is one row of it. Reading down a column shows what one removal "
           "did to everything at once, which is the only way to notice "
           "that a component can help one head and not the other.")
    order = ["full"] + [a for a, _, _ in BA.ARMS]
    metrics = BA.CLASSIFICATION + BA.SURVIVAL + BA.CALIBRATION + ["seconds"]
    rows = []
    for m in metrics:
        row = [BA.PRETTY.get(m, m)]
        for arm in order:
            d = 2 if m in ("logrank_chi2", "seconds") else 4
            row.append(BA.pm(BA.mean(summ, arm, m), BA.sd(summ, arm, m), d))
        rows.append(row)
    spec_table(doc, n,
               "The complete ablation matrix: every arm against every "
               "metric, mean ± fold SD, read from the ablation run's "
               f"own export ({os.path.basename(src)}). The first column is "
               "the full model; each other column removes one component "
               "and changes nothing else. Absolute values are lower than "
               "Section 6.6's because the ablation ran at reduced "
               "settings, and only differences between columns are "
               "interpreted.",
               ["Metric", "full"] + [SHORT_ARM.get(a, a)
                                      for a, _, _ in BA.ARMS], rows,
               widths=[1.25] + [0.655] * 8, font=6.5)

    # ---- 6.14.2 the survival head ---------------------------------------- #
    head(doc, "6.14.2 The Effect on the Survival Head")
    up = [a for a, _, _ in BA.ARMS if (E[a]["c_index"].get("delta") or 0) > 0]
    both = [a for a, _, _ in BA.ARMS
            if (E[a]["balanced_accuracy"].get("delta") or 0) < 0
            and (E[a]["c_index"].get("delta") or 0) < 0]
    best = max(up, key=lambda a: E[a]["c_index"]["delta"]) if up else None
    full_c = BA.mean(summ, "full", "c_index")
    rows = [[lab[a], BA.f(E[a]["c_index"].get("arm_mean")),
             BA.sgn(E[a]["c_index"].get("delta")),
             BA.f(E[a]["c_index"].get("se")),
             BA.f(E[a]["c_index"].get("z"), 2),
             BA.sgn(E[a]["balanced_accuracy"].get("delta"))]
            for a, _, _ in BA.ARMS]
    spec_table(doc, n,
               "The C-index when each component is removed, against the "
               f"full model's {BA.f(full_c)}, with the change in balanced "
               "accuracy beside it for comparison. No Floors column "
               "appears: the ±0.01 of Section 6.9 was measured on "
               "balanced accuracy, and carrying it to this scale would be "
               "an assumption rather than a measurement.",
               ["Component removed", "C-index", "Δ C-index", "SE",
                "|Δ|/SE", "Δ BAcc"], rows,
               widths=[2.1, 0.85, 0.9, 0.75, 0.75, 0.9], font=8.5)
    R.rich(doc, [("This is the finding the headline table hides. ", True),
                 (f"Removing a component moved the C-index upward for "
                  f"{BA._word(len(up))} of the seven arms"
                  + (", the largest being "
                     + lab[best] + " at "
                     + BA.sgn(E[best]['c_index']['delta']) + ". "
                     if best else ". ")
                  + f"Only {BA._word(len(both))} arm"
                  + ("" if len(both) == 1 else "s")
                  + " hurt both heads at once"
                  + ((": " + ", ".join(lab[a] for a in both) + ". ")
                     if both else ". ")
                  + "The structural components buy a little classification "
                    "accuracy and buy nothing measurable for survival "
                    "ranking. These are small moves, none of them is "
                    "supported by a floor measured on this scale, and the "
                    "claim is therefore deliberately weak — but a "
                    "design justified by its graph machinery has to answer "
                    "it, and this report records it rather than explaining "
                    "it away.", False)])

    # ---- 6.14.3 calibration ----------------------------------------------- #
    head(doc, "6.14.3 The Effect on Calibration and Confidence")
    cal = BA.CALIBRATION
    rows = [["Full model (its value, not a change)"]
            + [BA.f(BA.mean(summ, "full", m)) for m in cal]]
    rows += [[lab[a]] + [BA.sgn(E[a][m].get("delta")) for m in cal]
             for a, _, _ in BA.ARMS]
    spec_table(doc, n,
               "Calibration and confidence, as the change from the full "
               "model. For log loss, the Brier score and the calibration "
               "error a SMALLER value is better, so a positive change here "
               "is a worse model — the opposite of every other table "
               "in this section. The mean predictive entropy is neither "
               "better nor worse, only more or less confident.",
               ["Component removed"] + [BA.PRETTY[m] for m in cal], rows,
               widths=[2.3, 0.95, 0.95, 1.2, 1.1], font=8.0)
    ece_full = BA.mean(summ, "full", "ece")
    ece_nc = E["no_clinical"]["ece"].get("arm_mean")
    ent_full = BA.mean(summ, "full", "mean_predictive_entropy")
    ent_nc = E["no_clinical"]["mean_predictive_entropy"].get("arm_mean")
    P(doc, f"One row needs reading carefully. Removing the clinical "
           f"covariates improves the calibration error, from "
           f"{BA.f(ece_full)} to {BA.f(ece_nc)}. That is not a better "
           f"model. A model that has lost its most informative input "
           f"predicts close to the class prior, and a prediction near the "
           f"prior is easy to calibrate and useless to a clinician: the "
           f"same arm's mean predictive entropy rises from "
           f"{BA.f(ent_full)} to {BA.f(ent_nc)} nats, which is the model "
           f"saying it does not know. Calibration error alone cannot rank "
           f"these arms, which is why it is tabulated beside the "
           f"discrimination metrics and never instead of them.")

    # ---- 6.14.4 groups ----------------------------------------------------- #
    head(doc, "6.14.4 Grouped Reading")
    rows = []
    for g in ("Input", "Architecture", "Objective"):
        arms = [a for a, _, gg in BA.ARMS if gg == g]
        ds = [E[a]["balanced_accuracy"].get("delta") for a in arms]
        ds = [d for d in ds if d is not None]
        worst = min(arms, key=lambda a: E[a]["balanced_accuracy"]["delta"])
        rows.append([g, str(len(arms)), BA.sgn(sum(ds)) if ds else "—",
                     lab[worst],
                     BA.sgn(E[worst]["balanced_accuracy"]["delta"]),
                     str(sum(1 for a in arms
                             if E[a]["balanced_accuracy"].get("outside_floor")))])
    spec_table(doc, n,
               "The arms collapsed into the three groups they belong to. "
               "The summed delta is a sum of measured single removals and "
               "NOT the effect of removing a whole group: the arms were "
               "never removed together, so the interactions were never "
               "measured and components can overlap in what they supply.",
               ["Group", "Arms", "Summed Δ BAcc", "Largest single arm",
                "Its Δ", "Arms outside the floor"], rows,
               widths=[1.0, 0.5, 1.1, 1.9, 0.75, 1.15], font=8.5)

    # ---- 6.14.5 cost -------------------------------------------------------- #
    head(doc, "6.14.5 What Each Component Costs to Keep")
    full_s = BA.mean(summ, "full", "seconds")
    rows = []
    for a, l, _ in BA.ARMS:
        s = BA.mean(summ, a, "seconds")
        rows.append([l, BA.f(s, 1),
                     BA.sgn((s - full_s) if (s and full_s) else None, 1),
                     BA.f((full_s / s) if (s and full_s) else None, 2),
                     BA.sgn(E[a]["balanced_accuracy"].get("delta"))])
    spec_table(doc, n,
               f"Fit time per fold for each arm against the full model's "
               f"{BA.f(full_s, 0)} s, and what that time buys. A speed-up "
               f"above 1.00 means the model is faster without the "
               f"component.",
               ["Component removed", "Seconds", "Δ Seconds",
                "Speed-up", "Δ BAcc"], rows,
               widths=[2.2, 0.95, 1.0, 0.85, 1.0], font=8.5)
    pg = E["no_patient_graph"]["balanced_accuracy"]
    s_pg = BA.mean(summ, "no_patient_graph", "seconds")
    P(doc, f"The learned patient graph is the component worth naming "
           f"here. It is the most expensive part of the model, and "
           f"removing it makes a fold "
           f"{BA.f((full_s / s_pg) if (s_pg and full_s) else None, 2)}"
           f"× faster for {BA.sgn(pg.get('delta'))} balanced "
           f"accuracy, {BA.f(pg.get('floors'), 1)} times the noise floor. "
           f"Anyone reproducing this work on a tight compute budget should "
           f"drop it first. That is an uncomfortable sentence about a "
           f"component the architecture was partly designed around, and it "
           f"is the measurement rather than an opinion.")
    for fig, cap in (
        ("figA2_class_vs_survival.png",
         "The two prediction heads disagree about every component. Each "
         "mark is one removal, placed by its effect on balanced accuracy "
         "and on the C-index. A component that earned its place in both "
         "heads would sit below and left of the origin; the two clinical "
         "arms are off this scale and their coordinates are printed on "
         "the panel."),
        ("figA3_cost.png",
         "Fit time against what the component buys. Left of the dashed "
         "line the model is cheaper without the component; the shaded "
         "band is the measured ±0.01 noise floor. The cheap arms "
         "cluster near zero effect."),
    ):
        path = os.path.join(ROOT, "deliverables", "ablation", fig)
        if os.path.isfile(path):
            label = n.f()
            R.caption(doc, label + ":", cap)
            CAPTIONS.append((label + ":", cap))
            R.add_figure(doc, path, width=5.4)


if __name__ == "__main__":
    raise SystemExit(main())
