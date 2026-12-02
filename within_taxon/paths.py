from pathlib import Path
import os


def report_directory():
    default = Path(__file__).resolve().parents[1] / "results" / "within_taxon"
    return Path(os.environ.get("WITHIN_TAXON_REPORT", default)).expanduser().resolve()
