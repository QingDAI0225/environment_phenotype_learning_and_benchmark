#!/usr/bin/env python3
"""Check packaged file identities, code syntax, coverage and current sample groups."""
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(newline="") as f: return list(csv.DictReader(f, delimiter="\t"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
issues = []
for manifest in (ROOT / "CODE_SHA256.tsv", ROOT / "RESULT_SHA256.tsv", ROOT / "manuscript_outputs/RESULT_FILES.tsv"):
    for row in rows(manifest):
        base = ROOT / "manuscript_outputs" if manifest.name == "RESULT_FILES.tsv" else ROOT
        f = base / row["file"]
        if not f.is_file() or sha(f) != row["sha256"]: issues.append(f"Hash mismatch: {f}")
files = [p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts]
for f in files:
    if f.stat().st_size >= 100 * 1024 * 1024: issues.append(f"GitHub file-size limit: {f}")
    if f.suffix == ".py":
        try: ast.parse(f.read_text(), filename=str(f))
        except SyntaxError as e: issues.append(str(e))
for f in ROOT.rglob("*"):
    if f.is_symlink() and (not f.exists() or not f.resolve().is_relative_to(ROOT)): issues.append(f"External/broken symlink: {f}")
for row in rows(ROOT / "MANUSCRIPT_CODE_MAP.tsv"):
    for key in ("entrypoint", "frozen_reference"):
        if not (ROOT / row[key]).is_file(): issues.append(f"Missing {key}: {row[key]}")
within = ROOT / "within_taxon"
taxa = rows(within / "inputs/groups.tsv")
if len(taxa) != 9 or Counter(r["rank"] for r in taxa) != {"F": 2, "G": 4, "S": 3}:
    issues.append("Unexpected exact-taxid groups")
pool = rows(within / "inputs/candidate_read_pool.tsv")
if len(pool) != 17318 or len({(r["biosample_accession"], r["read_id"]) for r in pool}) != len(pool):
    issues.append("Exact-taxid candidate pool is incomplete or overlaps between groups")
if any(r["mode"] != "exact_taxid" for r in pool): issues.append("Non-exact assignment rule in candidate pool")
if {r["taxid"] for r in pool} != {r["taxid"] for r in taxa}: issues.append("Candidate taxids differ from frozen groups")
audit = json.loads((ROOT / "manuscript_outputs/within_taxon/REPORT_AUDIT.json").read_text())
if not audit["complete"] or audit["n_taxa"] != 9 or set(audit["n_permutations"].values()) != {5000}:
    issues.append("Incomplete within-taxon result audit")
for name, expected in audit["table_sha256"].items():
    if sha(ROOT / "manuscript_outputs/within_taxon" / name) != expected: issues.append(f"Within-taxon table changed: {name}")
functions = json.loads((within / "NUMERICAL_FUNCTIONS.json").read_text())
for name, expected in functions.items():
    filename, function = name.split(":")
    node = next(n for n in ast.parse((within / filename).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == function)
    if hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest() != expected:
        issues.append(f"Numerical function changed: {name}")
for removed in ["within_taxon/source", "within_taxon/candidate_preparation", "within_taxon/permutation", "within_taxon/observed", "tools/install_frozen_sources.py"]:
    if (ROOT / removed).exists(): issues.append(f"Unexpected workflow directory: {removed}")
groups = rows(ROOT / "pacbio_validation/external_test/metadata/evaluation_groups.tsv")
counts = Counter(r["evaluation_panel"] for r in groups)
if counts["canonical"] != 48 or counts["challenging"] != 85 or len(groups) != 150:
    issues.append(f"Unexpected PacBio groups: {counts}")
if (ROOT / "fusion").exists(): issues.append("Fusion remains in active package")
for f in [ROOT / "manuscript_evaluation/build_manuscript_results.py", ROOT / "manuscript_evaluation/export_overleaf_core_table.py"]:
    if "final_fusion" in f.read_text(): issues.append(f"Fusion dependency: {f}")
result = {"status": "passed" if not issues else "failed", "python_files": sum(f.suffix == ".py" for f in files), "files": len(files), "pacbio_cached_samples": len(groups), "pacbio_canonical": counts["canonical"], "pacbio_challenging": counts["challenging"], "issues": issues}
print(json.dumps(result, indent=2))
raise SystemExit(bool(issues))
