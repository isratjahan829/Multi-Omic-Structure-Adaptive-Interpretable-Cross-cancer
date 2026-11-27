"""Check that the report, the notebook and the run exports all say the same thing.

    python scripts/verify_consistency.py

This exists because of a real failure. The notebook used to retrain the model
at a reduced configuration and print its own numbers, while the report was
built from the full runs in runs_pan_cohort/ and runs_pan_stage/. Both were
honest on their own terms and neither shared a single figure with the other,
which is indistinguishable, to a reader, from one of them being wrong.

Four things are compared here:

  1.  the run exports (CSV and JSON in the run directories), read through
      scripts/report_analysis.py -- the same module the report uses;
  2.  deliverables/manuscript_payload.json, which the report is built from;
  3.  the text of the built report, deliverables/*.docx;
  4.  the executed notebook, notebooks/mosaic_gnn_executed.ipynb, whose
      Section 2 prints the same quantities.

Every headline number must appear in all four. A number present in one and
absent or different in another is reported as a FAIL and the script exits
non-zero, so this can be wired into a pre-submission check.

The comparison against the report and the notebook is textual: the formatted
number is searched for in the rendered text. That is deliberately crude and
it is the right crudeness -- it checks what a reader would actually see on
the page, not what a data structure holds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import report_analysis as RA          # noqa: E402


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def docx_text(path: str) -> str:
    """All the text of a .docx, including tables, as one string."""
    if not os.path.isfile(path):
        return ""
    out = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not (name.startswith("word/") and name.endswith(".xml")):
                continue
            xml = z.read(name).decode("utf-8", "replace")
            out.append(re.sub(r"<[^>]+>", " ", xml))
    return " ".join(out)


def notebook_markdown(path: str) -> str:
    """The markdown source of a notebook, where its prose warnings live."""
    if not os.path.isfile(path):
        return ""
    with open(path) as fh:
        nb = json.load(fh)
    return "\n".join("".join(c.get("source", []))
                     for c in nb.get("cells", [])
                     if c.get("cell_type") == "markdown")


def notebook_text(path: str) -> str:
    """Every stdout stream and text output of an executed notebook."""
    if not os.path.isfile(path):
        return ""
    with open(path) as fh:
        nb = json.load(fh)
    out = []
    for cell in nb.get("cells", []):
        for o in cell.get("outputs", []):
            for key in ("text",):
                v = o.get(key)
                if isinstance(v, list):
                    out.append("".join(v))
                elif isinstance(v, str):
                    out.append(v)
            data = o.get("data") or {}
            v = data.get("text/plain")
            if isinstance(v, list):
                out.append("".join(v))
            elif isinstance(v, str):
                out.append(v)
    return "\n".join(out)


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
class Checker:
    def __init__(self, report: str, nb: str, strict_nb: bool):
        self.report = squash(report)
        self.nb = squash(nb)
        self.strict_nb = strict_nb
        self.rows: list[tuple] = []

    @staticmethod
    def _forms(value: float, decimals=(4, 3, 2, 1)) -> list[str]:
        """The ways a number may legitimately have been printed."""
        out = []
        for d in decimals:
            out.append(f"{value:.{d}f}")
        if abs(value) >= 1000 and float(value).is_integer():
            out.append(f"{int(value):,}")
            out.append(str(int(value)))
        elif float(value).is_integer():
            out.append(str(int(value)))
        if value != 0 and abs(value) < 1e-3:
            out.append(f"{value:.2e}")
        return out

    def number(self, label: str, value, payload_value=None):
        """Check one measured number against the payload, report and notebook."""
        if value is None:
            self.rows.append((label, "—", "MISSING", "", "", "FAIL"))
            return
        value = float(value)
        pay = ("n/a" if payload_value is None
               else ("PASS" if abs(float(payload_value) - value) <= 1e-9
                     else f"FAIL ({payload_value})"))
        forms = self._forms(value)
        in_report = any(f in self.report for f in forms)
        in_nb = any(f in self.nb for f in forms)
        verdict = "PASS"
        if pay.startswith("FAIL") or not in_report:
            verdict = "FAIL"
        elif not in_nb:
            verdict = "FAIL" if self.strict_nb else "WARN"
        self.rows.append((label, f"{value:.6g}", pay,
                          "yes" if in_report else "NO",
                          "yes" if in_nb else "NO", verdict))

    def report_only(self, label: str, value, decimals=(4, 3, 2, 1)):
        """A number that need not be printed by the notebook.

        `decimals` narrows which printed forms count as a match, for
        quantities the report deliberately rounds (a percentage share to one
        decimal, say) where a looser search would match an unrelated cell.
        """
        if value is None:
            self.rows.append((label, "—", "n/a", "", "", "FAIL"))
            return
        value = float(value)
        forms = self._forms(value, decimals)
        ok = any(f in self.report for f in forms)
        self.rows.append((label, f"{value:.6g}", "n/a",
                          "yes" if ok else "NO", "-",
                          "PASS" if ok else "FAIL"))

    def render(self) -> int:
        w = max(len(r[0]) for r in self.rows) + 2
        print(f"{'check'.ljust(w)}{'value':>14}  {'payload':<14}"
              f"{'report':<8}{'notebook':<10}verdict")
        print("-" * (w + 60))
        for label, value, pay, rep, nb, verdict in self.rows:
            print(f"{label.ljust(w)}{value:>14}  {pay:<14}{rep:<8}"
                  f"{nb:<10}{verdict}")
        fails = sum(1 for r in self.rows if r[5] == "FAIL")
        warns = sum(1 for r in self.rows if r[5] == "WARN")
        print("-" * (w + 60))
        print(f"{len(self.rows)} checks: {len(self.rows) - fails - warns} "
              f"PASS, {warns} WARN, {fails} FAIL")
        return fails


def ablation_study_checks(runs: str) -> list:
    """Check the standalone ablation study against the run's own export.

    Two questions, both answerable without rebuilding anything. Does every
    delta printed in its focused balanced-accuracy table equal the arm mean
    minus the full mean, as the export records them? And does the document
    carry the same numbers as the CSV beside it? A hand-edited table fails
    the first; a document rebuilt against a different run fails the second.
    """
    out = []
    folder = os.path.join(REPO, "deliverables", "ablation")
    table = os.path.join(folder, "tableA2b_balanced_accuracy.csv")
    doc = os.path.join(folder, "ABLATION_STUDY.docx")
    export = os.path.join(runs, os.path.basename(runs).replace(
        "runs_pan_", "") + "_ablation.json")
    if not os.path.isfile(table):
        out.append(("ablation study built from the run export", "SKIP",
                    "no deliverables/ablation; run "
                    "scripts/build_ablation_study.py"))
        return out
    if not os.path.isfile(export):
        out.append(("ablation study built from the run export", "SKIP",
                    f"no ablation export at {export}"))
        return out
    with open(export) as fh:
        summ = json.load(fh)

    def m(arm):
        v = ((summ.get(arm) or {}).get("balanced_accuracy") or {}).get("mean")
        return float(v) if isinstance(v, (int, float)) else None

    full = m("full")
    worst, n = 0.0, 0
    with open(table, newline="") as fh:
        rows = list(csv.DictReader(fh))
    # The CSV carries the readable component name, so map it back to the arm.
    import build_ablation_study as BA
    by_label = {lab: arm for arm, lab, _ in BA.ARMS}
    for r in rows:
        arm = by_label.get(r["Component removed"])
        a, d = m(arm), r.get("Delta")
        if a is None or full is None or d in (None, "", "—"):
            continue
        worst = max(worst, abs((a - full) - float(d)))
        n += 1
    ok = n == len(BA.ARMS) and worst < 5e-5
    out.append(("ablation study built from the run export",
                "PASS" if ok else "FAIL",
                f"{n} arms, every delta reproduces to {worst:.1e}" if ok
                else f"{n} arms checked, worst disagreement {worst:.1e}"))

    if os.path.isfile(doc):
        text = squash(docx_text(doc))
        missing = [r["Component removed"] for r in rows
                   if squash(r["Delta"]) not in text]
        out.append(("ablation study document matches its tables",
                    "PASS" if not missing else "FAIL",
                    f"all {len(rows)} deltas appear in the .docx"
                    if not missing
                    else "absent from the document: " + ", ".join(missing)))
    else:
        out.append(("ablation study document matches its tables", "SKIP",
                    "no ABLATION_STUDY.docx"))
    return out


def docx_paragraphs(path: str) -> list:
    """The document's paragraphs, in order, as plain strings.

    docx_text() flattens every part of the package into one space-separated
    blob, which is right for "does this number appear anywhere" and wrong
    for "is this line a heading". The structural checks need the second.
    """
    import html as _html
    if not os.path.isfile(path):
        return []
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    text = _html.unescape(re.sub(r"<[^>]+>", "", xml))
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def capstone_checks(path: str, facts: dict) -> list:
    """Check the CLO-structured capstone report, if it has been built.

    It is generated from the same exports by the same chapter functions as
    the main report, so its numbers cannot disagree; what CAN go wrong is
    the restructuring itself. These checks cover that: the ten chapters and
    three appendices in the order the department's template fixes, every
    cross-reference resolving after renumbering, the headline figures
    present, and every page the student must complete still marked as such
    rather than quietly filled with invented content.
    """
    out = []
    if not os.path.isfile(path):
        out.append(("capstone report structure", "SKIP",
                    "not built; run scripts/build_capstone_report.py"))
        return out
    text = docx_text(path)
    paras = docx_paragraphs(path)
    body = "\n".join(paras)

    wanted = [
        "Introduction", "Background and Literature Review",
        "Requirement Analysis and Specification", "System Design",
        "Implementation", "Testing, Experimentation and Validation",
        "Societal, Health, Safety, Legal and Cultural Impact Assessment",
        "Sustainability and Ethics",
        "Project Management and Cost Analysis",
        "Conclusion and Future Work",
    ]
    # A chapter opening is the paragraph "Chapter N" followed by the title.
    seen = {}
    for i, para in enumerate(paras[:-1]):
        m = re.fullmatch(r"Chapter (\d+)", para)
        if m:
            seen.setdefault(int(m.group(1)), (i, paras[i + 1]))
    missing, wrong_title = [], []
    for i, title in enumerate(wanted, 1):
        if i not in seen:
            missing.append(f"Chapter {i}")
        elif seen[i][1] != title:
            wrong_title.append(f"Chapter {i} reads '{seen[i][1]}'")
    order = [seen[i][0] for i in sorted(seen) if i in seen]
    ordered = order == sorted(order)
    ok = not missing and not wrong_title and ordered
    out.append(("capstone has the ten chapters the template fixes",
                "PASS" if ok else "FAIL",
                "all ten present, correctly titled and in order" if ok
                else "; ".join(missing + wrong_title
                               + ([] if ordered else ["out of order"]))))

    apps = [l for l in ("A", "B", "C") if f"Appendix {l}" in paras]
    out.append(("capstone has appendices A, B and C",
                "PASS" if len(apps) == 3 else "FAIL",
                "all three present" if len(apps) == 3
                else "present: " + (", ".join(apps) or "none")))

    front = ["Declaration of Originality", "Certificate of Approval",
             "Abstract", "Acknowledgements", "Table of Contents",
             "List of Figures", "List of Tables"]
    gone = [f for f in front if f not in paras]
    out.append(("capstone front matter complete",
                "PASS" if not gone else "FAIL",
                "all seven front-matter parts present" if not gone
                else "missing: " + ", ".join(gone)))

    heads = set()
    for para in paras:
        # "6.14 Title", not a table cell that begins with a decimal.
        m = re.match(r"((?:[1-9]|10)\.\d+(?:\.\d+)?)\s+[A-Z]", para)
        if m:
            heads.add(m.group(1))
    refs, bad = 0, set()
    for m in re.finditer(r"Sections?\s+((?:\d+\.\d+(?:\.\d+)?)"
                         r"(?:(?:,\s+|\s+and\s+|\s+to\s+)"
                         r"\d+\.\d+(?:\.\d+)?)*)", body):
        for num in re.findall(r"\d+\.\d+(?:\.\d+)?", m.group(1)):
            refs += 1
            if num not in heads:
                bad.add(num)
    out.append(("capstone cross-references resolve after renumbering",
                "PASS" if not bad and refs else "FAIL",
                f"{refs} references, all resolve to one of {len(heads)} "
                f"numbered headings" if not bad and refs
                else ("unresolved: " + ", ".join(sorted(bad)) if bad
                      else "no cross-references found at all")))

    # The headline numbers must be the same ones the other documents carry.
    wrong = []
    for key, label in (("mosaic_c_index", "C-index"),
                       ("mosaic_auroc", "AUROC"),
                       ("mosaic_balanced_accuracy", "balanced accuracy")):
        v = ((facts.get("cohort") or {}).get(key))
        if isinstance(v, (int, float)) and f"{v:.4f}" not in squash(text):
            wrong.append(f"{label} {v:.4f}")
    out.append(("capstone carries the same headline numbers",
                "PASS" if not wrong else "FAIL",
                "C-index, AUROC and balanced accuracy all match the payload"
                if not wrong else "absent from the capstone: "
                + ", ".join(wrong)))

    # The pages that are the student's to write must still say so.
    marks = text.count("TO BE COMPLETED BY THE STUDENT")
    out.append(("capstone leaves the personal pages to the student",
                "PASS" if marks >= 5 else "FAIL",
                f"{marks} sections marked for completion (declaration, "
                f"certificate, acknowledgements, logbook, contributions, "
                f"peer evaluation, similarity report, reflection)"
                if marks >= 5 else
                f"only {marks} marked; a logbook or similarity report that "
                f"is no longer marked may have been invented"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(REPO, "runs_pan_cohort"))
    ap.add_argument("--runs-stage", dest="runs_stage",
                    default=os.path.join(REPO, "runs_pan_stage"))
    ap.add_argument("--payload", default=os.path.join(
        REPO, "deliverables", "manuscript_payload.json"))
    ap.add_argument("--figures", default=os.path.join(REPO, "figures"))
    ap.add_argument("--rebuild-report", action="store_true",
                    help="also rebuild the report and check that the shipped "
                         ".docx matches it; slow, because the build renders "
                         "the document twice to measure its contents page")
    ap.add_argument("--report", default=os.path.join(
        REPO, "deliverables", "CSE400B-MOSAIC-GNN-Report.docx"))
    ap.add_argument("--capstone", default=os.path.join(
        REPO, "deliverables", "CSE400B-Capstone-Report.docx"))
    ap.add_argument("--notebook", default=os.path.join(
        REPO, "notebooks", "mosaic_gnn_executed.ipynb"))
    ap.add_argument("--strict-notebook", action="store_true",
                    help="treat a number missing from the notebook as a "
                         "failure rather than a warning")
    a = ap.parse_args()

    for path, what in ((a.payload, "payload"), (a.report, "report")):
        if not os.path.isfile(path):
            print(f"ERROR: the {what} is missing: {path}")
            return 2
    with open(a.payload) as fh:
        payload = json.load(fh)
    facts = payload["facts"]

    A = RA.analyse(a.runs)
    S = RA.analyse(a.runs_stage)

    nb_text = notebook_text(a.notebook)
    nb_md = squash(notebook_markdown(a.notebook))
    if not nb_text:
        print(f"note: no executed notebook at {a.notebook}; its column will "
              "read NO throughout")

    c = Checker(docx_text(a.report), nb_text, a.strict_notebook)

    # -- headline metrics, both targets ---------------------------------- #
    pairs = [("balanced_accuracy", "mosaic_balanced_accuracy"),
             ("accuracy", "mosaic_accuracy"),
             ("auroc", "mosaic_auroc"), ("auprc", "mosaic_auprc"),
             ("mcc", "mosaic_mcc"), ("f1_macro", "mosaic_f1_macro"),
             ("ece", "mosaic_ece"), ("c_index", "mosaic_c_index")]
    for target, res in (("cohort", A), ("stage_binary", S)):
        for metric, fact in pairs:
            c.number(f"{target}: {metric}", res["panel"].get(metric),
                     facts[target].get(fact))

    # -- dataset --------------------------------------------------------- #
    d = A["descriptives"]
    c.number("dataset: patients", d["patients_total"],
             facts["cohort"]["n_patients"])
    c.number("dataset: deaths", d["events_total"],
             facts["cohort"]["n_events"])
    c.number("dataset: studies", d["n_cohorts"],
             facts["cohort"]["n_cohorts"])
    c.report_only("dataset: normalised entropy", d["entropy_ratio"])
    c.report_only("dataset: imbalance ratio", d["imbalance_ratio"])

    # -- molecular gain, the project's positive finding ------------------ #
    for target in ("cohort", "stage_binary"):
        mg = facts[target]["molecular_gain"]
        cc = facts[target]["paired"]["models"]["cox_clinical_only"]
        c.number(f"{target}: molecular gain", mg["delta"],
                 mg["molecular"] - mg["clinical_only"])
        c.number(f"{target}: MOSAIC over clinical Cox", cc["cindex_delta"],
                 cc["cindex_delta"])

    # -- model size and the gap ------------------------------------------ #
    c.number("model: trainable parameters",
             A["cost"]["trainable_parameters"])
    c.number("model: parameters per patient",
             A["cost"]["parameters_per_patient"])
    c.report_only("gap: largest discriminative gap", A["gap"]["max_gap"])
    c.report_only("gap: mean absolute gap", A["gap"]["mean_abs_gap"])

    # -- ablation -------------------------------------------------------- #
    c.number("ablation: full model BAcc", A["ablation"]["full"],
             facts["cohort"]["ablation"]["full_bacc"])
    for arm in A["ablation"]["arms"]:
        c.number(f"ablation: {arm['arm']}", arm["delta"],
                 facts["cohort"]["ablation"]["arms"][arm["arm"]]["delta"])

    # -- permutation ----------------------------------------------------- #
    for metric, key in (("balanced_accuracy", "bacc"), ("auroc", "auroc"),
                        ("c_index", "cindex")):
        row = next(r for r in A["permutation"]["rows"]
                   if r["metric"] == metric)
        c.number(f"permutation: {metric} null mean", row["null_mean"],
                 facts["cohort"]["permutation_values"][key]["mean"])

    # -- sample size ----------------------------------------------------- #
    ss = A["samplesize"]
    c.number("samplesize: test BAcc gain",
             ss["test_balanced_accuracy"]["gain"],
             facts["cohort"]["sample_size"]["bacc_gain"])
    c.report_only("samplesize: BAcc slope per doubling",
                  ss["test_balanced_accuracy"]["slope_per_doubling"])

    # -- transfer -------------------------------------------------------- #
    lc = A["loco"]
    c.number("loco: median transfer C-index", lc["median"],
             facts["cohort"]["loco"]["median"])
    c.number("loco: cohorts above 0.5", lc["n_above_half"],
             facts["cohort"]["loco"]["n_above_half"])
    c.report_only("loco: cohorts significant after FDR", lc["n_q_lt_05"])
    an = lc["classification_anomaly"]
    c.report_only("loco anomaly: median single-class recall", an["median"])
    c.report_only("loco anomaly: cohorts above 0.9", an["n_above_90"])
    c.report_only("loco anomaly: cohorts at exactly 1.000", an["n_exactly_1"])
    c.report_only("loco: corr(event rate, C-index), all cohorts",
                  lc["groups"]["all"]["corr_event_rate"]["r"])

    # -- interpretation -------------------------------------------------- #
    it = A["interpretation"]
    for block in ("ig_mut", "ig_cna", "ig_exp"):
        c.report_only(f"attribution share: {block}",
                      100 * it["blocks"][block]["share"], decimals=(1,))

    fails = c.render()

    # -- structural invariants that are not single numbers --------------- #
    print()
    extra = []
    for name, res in (("cohort", A), ("stage_binary", S)):
        con = res["consistency"]
        ok = con and con["max_abs_diff"] < 1e-9
        extra.append((f"{name}: pooled metrics reproduce from per-class",
                      "PASS" if ok else "FAIL",
                      f"max |diff| = {con['max_abs_diff']:.2e}" if con
                      else "per-class export absent"))
        pr = res["paired"]
        ok = pr and pr["q_max_abs_diff"] < 1e-9
        extra.append((f"{name}: Benjamini-Hochberg q reproduces",
                      "PASS" if ok else "FAIL",
                      f"max |diff| = {pr['q_max_abs_diff']:.2e}" if pr
                      else "paired export absent"))
    # Every "Section N.M" the report points at must exist as a heading.
    # Renumbering a chapter is exactly how a cross-reference goes stale, and
    # a stale one sends a reader to the wrong page.
    raw = docx_text(a.report)
    heads = set(re.findall(r"(?<![\d.])(\d+\.\d+(?:\.\d+)?) [A-Z]", raw))
    refs = set(re.findall(r"Section (\d+\.\d+(?:\.\d+)?)", raw))
    stale = sorted(refs - heads)
    extra.append(("report cross-references all resolve",
                  "PASS" if not stale else "FAIL",
                  f"{len(refs)} references checked" if not stale
                  else "no heading for: " + ", ".join(stale)))

    # The headline tables come from a single fold. If a multi-fold summary
    # ever appears, the documents' "one held-out fold" wording is stale and
    # has to be revisited, so the state of the run directory is checked
    # against what the report says rather than trusted to stay put.
    multi = [f for f in (os.path.join(a.runs, "cohort_results.json"),
                         os.path.join(a.runs_stage,
                                      "stage_binary_results.json"))
             if os.path.isfile(f)]
    says_single = "single held-out fold" in c.report
    if multi:
        extra.append(("single-fold wording matches the run directory",
                      "FAIL",
                      "a multi-fold summary now exists (" +
                      ", ".join(os.path.basename(f) for f in multi) +
                      ") but the report still describes one fold"))
    else:
        extra.append(("single-fold wording matches the run directory",
                      "PASS" if says_single else "FAIL",
                      "no multi-fold summary exists and the report says so"
                      if says_single else
                      "the report does not state the single-fold limitation"))

    # Characters that Times New Roman does not carry through LibreOffice
    # render as a different glyph or get displaced, which the PDF makes
    # visible and the .docx does not. Combining marks (p-hat, x-bar) and a
    # handful of maths symbols were each caught that way once.
    import unicodedata
    allowed = set("—−\u03a3·\u0394\u221a–\u03ba±≥≤\u03c7≠…→•²"
                  "\u03b1\u03b2\u03b8\u03c4\u03bb")
    offenders = {}
    for ch in docx_text(a.report):
        if ord(ch) < 128 or ch in allowed:
            continue
        cat = unicodedata.category(ch)
        name = unicodedata.name(ch, "?")
        if cat.startswith("M") or "SUBSCRIPT" in name or ord(ch) > 0x2200:
            offenders[f"U+{ord(ch):04X} {name}"] = (
                offenders.get(f"U+{ord(ch):04X} {name}", 0) + 1)
    extra.append(("report uses only glyphs that render",
                  "PASS" if not offenders else "FAIL",
                  "no combining marks or unverified maths symbols"
                  if not offenders else
                  "; ".join(f"{k} x{v}" for k, v in offenders.items())))

    # A figure older than the run output it is drawn from is stale, and the
    # document would show last week's picture beside this week's numbers.
    newest_data, newest_name = 0.0, None
    for folder in (a.runs, a.runs_stage):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.endswith(".csv"):
                t = os.path.getmtime(os.path.join(folder, name))
                if t > newest_data:
                    newest_data, newest_name = t, name
    stale_figs = []
    if os.path.isdir(a.figures):
        for name in sorted(os.listdir(a.figures)):
            if not name.endswith(".png") or name.startswith("_notrun"):
                continue
            if os.path.getmtime(os.path.join(a.figures, name)) < newest_data:
                stale_figs.append(name)
    extra.append(("figures are newer than the run outputs",
                  "PASS" if not stale_figs else "FAIL",
                  f"all redrawn after {newest_name}" if not stale_figs
                  else "older than " + str(newest_name) + ": "
                       + ", ".join(stale_figs)))

    # The single-file runnable embeds the package and three scripts. If any
    # of them changed after it was last built, the file a reader downloads is
    # not the code this repository contains. Rebuilt to a temporary path and
    # compared, so the check cannot disturb the shipped file.
    standalone = os.path.join(REPO, "deliverables", "MOSAIC_GNN_complete.py")
    builder = os.path.join(HERE, "build_standalone.py")
    if os.path.isfile(standalone) and os.path.isfile(builder):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            probe = os.path.join(tmp, "rebuilt.py")
            r = subprocess.run([sys.executable, builder, "--out", probe],
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                extra.append(("standalone matches its sources", "FAIL",
                              "the builder failed: "
                              + (r.stderr.strip().splitlines() or [""])[-1]))
            else:
                with open(standalone, "rb") as f1, open(probe, "rb") as f2:
                    same = f1.read() == f2.read()
                extra.append(("standalone matches its sources",
                              "PASS" if same else "FAIL",
                              "a rebuild is byte-identical" if same else
                              "the shipped file differs from a rebuild; run "
                              "scripts/build_standalone.py"))

    # The shipped .docx can fall behind its builder exactly as the PDF did
    # once in this project's history. A rebuild is textually identical when
    # nothing has drifted, so compare the text -- not the bytes, because a
    # .docx is a zip and carries timestamps. Opt-in because the build runs
    # LibreOffice twice to measure the contents page.
    if a.rebuild_report:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            probe = os.path.join(tmp, "rebuilt.docx")
            r = subprocess.run(
                [sys.executable, os.path.join(HERE, "build_ewu_report.py"),
                 "--out", probe, "--workdir", os.path.join(tmp, "toc")],
                capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                extra.append(("report matches its builder", "FAIL",
                              "the builder failed: "
                              + (r.stderr.strip().splitlines() or [""])[-1]))
            else:
                same = squash(docx_text(a.report)) == squash(
                    docx_text(probe))
                extra.append(("report matches its builder",
                              "PASS" if same else "FAIL",
                              "a rebuild is textually identical" if same else
                              "the shipped .docx differs from a rebuild; run "
                              "scripts/build_ewu_report.py"))
    else:
        extra.append(("report matches its builder", "SKIP",
                      "pass --rebuild-report to check (runs the full build)"))

    # The claim that leave-one-cancer-out balanced accuracy is "near zero by
    # construction" was falsified and withdrawn. It may appear only inside a
    # sentence that says so. Anywhere else -- including a line printed by a
    # cell -- it is the retracted claim being made again.
    RETRACT = ("wrong", "falsif", "withdraw", "retract", "disprov",
               "earlier", "no longer")
    def bare_claims(text, label):
        out = []
        for m in re.finditer(r"near(?:ly)? zero", text, re.I):
            window = text[max(0, m.start() - 320): m.end() + 320].lower()
            if not any(w in window for w in RETRACT):
                out.append(label + ": ..." + text[max(0, m.start() - 60):
                                                  m.end() + 60].strip())
        return out
    offenders = bare_claims(squash(docx_text(a.report)), "report")
    offenders += bare_claims(c.nb, "notebook output")
    offenders += bare_claims(squash(notebook_markdown(a.notebook)),
                             "notebook prose")
    extra.append(("the retracted near-zero claim is only ever retracted",
                  "PASS" if not offenders else "FAIL",
                  "no bare restatement found" if not offenders
                  else offenders[0][:150]))

    nb_ok = "checks PASS" in c.nb
    # The anomaly must be disclosed, not quietly dropped, in both documents.
    disclosed_report = "UNEXPLAINED" in c.report.upper() or squash(
        "An Unexplained Anomaly") in c.report
    extra_disclosure = ("notebook discloses the transfer anomaly",
                        "PASS" if "UNEXPLAINED" in c.nb.upper()
                        else ("WARN" if not nb_text else "FAIL"),
                        "the notebook prints it" if "UNEXPLAINED" in c.nb.upper()
                        else "no disclosure found in the notebook output")
    extra.append(("report discloses the transfer anomaly",
                  "PASS" if disclosed_report else "FAIL",
                  "Section 6.14.1 is present" if disclosed_report
                  else "no disclosure found in the report"))
    extra.append(extra_disclosure)
    extra.append(("notebook ran its own self-check",
                  "PASS" if nb_ok else ("WARN" if not nb_text else "FAIL"),
                  "Section 2 verification cell output present" if nb_ok
                  else "no verification output found in the notebook"))
    # The notebook must not present its reduced demonstration run as a
    # result: the warning has to be in the text.
    warned = any(t in nb_md for t in
                 ("not the report's figures",
                  "not the project's results",
                  "The reduced demonstration run starts here"))
    extra.append(("notebook labels the reduced run as a demonstration",
                  "PASS" if warned else ("WARN" if not nb_md else "FAIL"),
                  "the separating banner is present" if warned
                  else "no banner separating the reduced run"))
    # The standalone ablation study is generated from the same export the
    # report reads. If someone edits its tables by hand, or rebuilds it
    # against a different run, these two checks catch it.
    extra.extend(ablation_study_checks(a.runs))
    extra.extend(capstone_checks(a.capstone, facts))

    w = max(len(e[0]) for e in extra) + 2
    for label, verdict, note in extra:
        print(f"{label.ljust(w)}{verdict:<8}{note}")
        if verdict == "FAIL":
            fails += 1

    print()
    if fails:
        print(f"{fails} checks FAILED. The report, the notebook and the run "
              "exports do not all agree; rebuild with "
              "scripts/build_ewu_report.py and scripts/execute_notebook.py "
              "before submitting either.")
        return 1
    print("The run exports, the payload, the report and the executed "
          "notebook all agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
