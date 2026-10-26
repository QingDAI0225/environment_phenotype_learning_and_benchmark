"""Render the within-taxon manuscript figure from packaged tables."""
from pathlib import Path
import runpy,sys
HERE=Path(__file__).resolve().parents[1]/'within_taxon'
sys.path.insert(0,str(HERE))
sys.argv=[str(HERE/'report.py'),'--plot-only']
runpy.run_path(str(HERE/'report.py'),run_name='__main__')
