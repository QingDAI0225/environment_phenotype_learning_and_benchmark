"""Validate PacBio evaluation inputs and publish the resulting score tables."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from staged_output import stage_report


def checked_evaluation_panels(samples, group_rows):
    ids = {sample["biosample_accession"] for sample in samples}
    groups = {row["biosample"]: row for row in group_rows}
    if not ids or len(ids) != len(samples) or len(groups) != len(group_rows):
        raise ValueError("Expected one row per BioSample in each PacBio manifest")
    if ids != groups.keys():
        raise ValueError(f"PacBio BioSample coverage differs: missing={sorted(ids - groups.keys())}, "
                         f"extra={sorted(groups.keys() - ids)}")
    for sample in samples:
        accession = sample["biosample_accession"]
        group = groups[accession]
        if group["environment"].capitalize() != sample["environment"]:
            raise ValueError(f"{accession}: conflicting environment between PacBio manifests")
        if not group["bioproject"] or group["bioproject"] != sample["source_bioproject_accession"]:
            raise ValueError(f"{accession}: conflicting or missing BioProject in PacBio manifests")
        if group["source_panel"] != sample["source_panel"]:
            raise ValueError(f"{accession}: conflicting source panel between PacBio manifests")
        if group["evaluation_panel"] not in ("typical", "challenging", "excluded"):
            raise ValueError(f"{accession}: unknown evaluation panel {group['evaluation_panel']!r}")
    return {accession: row["evaluation_panel"] for accession, row in groups.items()}


def check_probabilities(values, source):
    if (values.dtype.kind not in "fiu" or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=-1, dtype=np.float64), 1, atol=1e-5, rtol=0)):
        raise ValueError(f"Invalid probabilities: {source}")


def report_directory(root, methods, full_set):
    if set(methods) == set(full_set):
        return root
    return root / "methods" / "+".join(sorted(methods))
