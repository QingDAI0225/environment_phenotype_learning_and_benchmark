#!/usr/bin/env python3
"""Format frozen PacBio external predictions by panel and BioProject."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "pacbio_external_by_bioproject.tsv"
SELECTED = ROOT.parents[1] / "pacbio_validation/data/panel_20_per_environment/selected_biosamples.tsv"
GROUPS = ROOT / "evaluation_groups.tsv"
WIDE = ROOT / "pacbio_external_by_bioproject_wide.tsv"
LATEX = ROOT.parents[1] / "manuscript/tables/pacbio_external_by_bioproject_current.tex"
AUDIT = ROOT / "pacbio_external_by_bioproject_wide.json"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
ABBR = dict(zip(CLASSES, "FGMSW", strict=True))
METHODS = (
    ("Family XGB", "xgb_family"),
    ("Species elastic net", "enet_species"),
    ("Species ABMIL", "taxonomy_abmil_species"),
    ("Genus ABMIL", "taxonomy_abmil_genus"),
    ("K-means XGB", "kmeans_xgb"),
    ("K-means LDA", "kmeans_lda"),
    ("Anchor allocation", "gmm_anchor"),
    ("ABMIL (3 seeds)", "evo2_abmil_3seed"),
    ("ABMIL (10 seeds)", "evo2_abmil_10seed"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_count(value: float) -> str:
    return str(round(value)) if abs(value - round(value)) < 1e-6 else f"{value:.2f}"


def latex_escape(value: str) -> str:
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                     ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        value = value.replace(old, new)
    return value


def main() -> None:
    with SOURCE.open(newline="") as handle:
        source_rows = list(csv.DictReader(handle, delimiter="\t"))
    with SELECTED.open(newline="") as handle:
        selected_rows = list(csv.DictReader(handle, delimiter="\t"))
    with GROUPS.open(newline="") as handle:
        assignment = {row["biosample"]: row for row in csv.DictReader(handle, delimiter="\t")}
    specimens: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for specimen in selected_rows:
        specimens[(assignment[specimen["biosample"]]["evaluation_panel"], specimen["environment"].capitalize(),
                   specimen["bioproject"])].append(specimen)
    groups: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in source_rows:
        key = (row["panel"], row["environment"], row["bioproject"])
        if row["method"] in groups[key]:
            raise ValueError(f"Repeated project/method: {key} {row['method']}")
        groups[key][row["method"]] = row
    expected_methods = {slug for _, slug in METHODS}
    if len(source_rows) != len(groups) * len(METHODS):
        raise ValueError("Wrong number of method/project rows")
    wide_rows = []
    for (panel, environment, project), methods in sorted(groups.items()):
        if set(methods) != expected_methods:
            raise ValueError(f"Missing method for {panel}/{project}/{environment}")
        representative = next(iter(methods.values()))
        n_samples = int(representative["n_samples"])
        source_metadata = representative["metadata"].replace("\n", " ").strip()
        metadata = source_metadata
        source_specimens = specimens[(panel, environment, project)]
        if len(source_specimens) != n_samples:
            raise ValueError(f"Missing specimen metadata: {panel}/{project}/{environment}")
        if project == "PRJEB83306":
            prefixes = Counter(row["sample_title"][:3].upper() for row in source_specimens)
            if prefixes not in ({"INF": 3}, {"EFF": 3, "SLU": 3}):
                raise ValueError("PRJEB83306 specimen types changed")
            detail = "; ".join(f"{name} {prefixes[key]}" for key, name in
                               (("INF", "influent"), ("EFF", "effluent"), ("SLU", "sludge")) if prefixes[key])
            metadata = f"[{detail}] " + metadata
        out = {"Panel": panel.capitalize(), "BioProject": project,
               "Label": environment, "Metadata": metadata, "n_samples": n_samples}
        for display, slug in METHODS:
            row = methods[slug]
            if (row["metadata"].replace("\n", " ").strip() != source_metadata
                    or int(row["n_samples"]) != n_samples
                    or row["biosamples"] != representative["biosamples"]):
                raise ValueError(f"Project identity mismatch: {panel}/{project}/{slug}")
            correct = float(row["correct_mean"])
            wrong = json.loads(row["wrong_class_counts"])
            if set(wrong) - set(CLASSES) or environment in wrong:
                raise ValueError(f"Invalid wrong-class counts: {panel}/{project}/{slug}")
            if abs(correct + sum(wrong.values()) - n_samples) > 1e-4:
                raise ValueError(f"Prediction counts do not sum: {panel}/{project}/{slug}")
            errors = ",".join(f"{ABBR[label]}{format_count(float(wrong[label]))}"
                              for label in CLASSES if label in wrong)
            out[display] = (f"{format_count(correct)}/{n_samples}"
                            + (f" ({errors})" if errors else ""))
        wide_rows.append(out)
    with WIDE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(wide_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(wide_rows)

    headers = ["BioProject", "Label", "Metadata"] + [name for name, _ in METHODS]
    lines = [r"\begin{landscape}", r"\begingroup", r"\fontsize{5.3}{6.2}\selectfont",
             r"\setlength{\tabcolsep}{1pt}", r"\renewcommand{\arraystretch}{1.08}",
             r"\begin{longtable}{@{}p{0.72in}p{0.55in}p{1.50in}*{9}{p{0.60in}}@{}}",
             r"\caption{PacBio HiFi external-panel predictions by BioProject. Entries give correctly classified BioSamples / total BioSamples; parentheses give counts predicted as other environments.}\label{tab:pacbio_projects}\\",
             r"\toprule", r"\multicolumn{3}{c}{Project and source metadata} & \multicolumn{4}{c}{Taxonomy} & \multicolumn{5}{c}{Evo2 embedding}\\",
             " & ".join(latex_escape(x) for x in headers) + r"\\", r"\midrule",
             r"\endfirsthead", r"\multicolumn{12}{l}{\emph{Continued from previous page}}\\",
             r"\toprule", " & ".join(latex_escape(x) for x in headers) + r"\\",
             r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    previous_panel = None
    for row in wide_rows:
        if row["Panel"] != previous_panel:
            if previous_panel is not None:
                lines.append(r"\addlinespace[2pt]")
            lines.append(r"\multicolumn{12}{l}{\textbf{" + row["Panel"] + r" panel}}\\")
            previous_panel = row["Panel"]
        # Full source titles remain in the TSV; keep the manuscript table readable.
        values = [row[name] for name in headers]
        values[2] = values[2][:117].rstrip() + "..." if len(values[2]) > 120 else values[2]
        cells = [latex_escape(str(value)) for value in values]
        cells[3:] = [cell.replace(",", r",\allowbreak ") for cell in cells[3:]]
        lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\end{longtable}",
                  r"\noindent\footnotesize F, freshwater; G, gut; M, marine; S, soil; W, wastewater. Three verified influent BioSamples were moved from challenging to canonical, and three activated-sludge BioSamples were selected by a fixed metadata-only hash rule to restore the challenging sample count. Seventeen other original-canonical Wastewater specimens were excluded from formal panel and combined scores; their original predictions remain archived. Each BioProject is shown separately for each evaluation group and label. K-means LDA cells average counts over nine independently scored replications and may be fractional. Other methods use the final ensemble predictions. Full source metadata are in the companion TSV.",
                  r"\endgroup", r"\end{landscape}", ""])
    LATEX.parent.mkdir(parents=True, exist_ok=True)
    LATEX.write_text("\n".join(lines))
    audit = {"n_rows": len(wide_rows), "n_bioprojects": len({r["BioProject"] for r in wide_rows}),
             "panel_rows": {panel: sum(r["Panel"] == panel for r in wide_rows)
                            for panel in ("Canonical", "Challenging")},
             "n_methods": len(METHODS), "source_sha256": sha256(SOURCE),
             "selected_manifest_sha256": sha256(SELECTED),
             "evaluation_groups_sha256": sha256(GROUPS),
             "script_sha256": sha256(Path(__file__)),
             "outputs_sha256": {path.name: sha256(path) for path in (WIDE, LATEX)}}
    AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] {len(wide_rows)} panel/BioProject/label rows, "
          f"{audit['n_bioprojects']} distinct BioProjects")


if __name__ == "__main__":
    main()
