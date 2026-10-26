"""Export the within-taxon observed/permutation summary table."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'within_taxon'))
from publication import export_tables
export_tables()
