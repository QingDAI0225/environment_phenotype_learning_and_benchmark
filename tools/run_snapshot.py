#!/usr/bin/env python3
"""Execute a retained candidate-preparation snapshot with only its workspace path adapted."""
import argparse, os, sys
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("snapshot", type=Path)
p.add_argument("--workspace", required=True, type=Path)
a, rest = p.parse_known_args()
f = a.snapshot.resolve()
source = f.read_text().replace("/work/qd33/DNA_language_model", str(a.workspace.resolve()))
sys.path.insert(0, str(f.parent))
sys.argv = [str(f), *rest]
exec(compile(source, str(f), "exec"), {"__name__": "__main__", "__file__": str(f)})
