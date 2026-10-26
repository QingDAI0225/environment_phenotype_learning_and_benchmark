#!/usr/bin/env python3
"""Reuse original fixed-model PCA preparation, adapting only the sample count."""
import importlib.util,inspect
from pathlib import Path
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[6])));REV=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
p=ROOT/'pacbio_validation/external_test/transform_pca.py';spec=importlib.util.spec_from_file_location('original_fixed_pca',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.PANEL=REV/'additions_panel/packed_panel';m.OUT=OUT/'pca'
source=inspect.getsource(m.main).replace('148','3');exec(compile(source,str(p)+'[3-sample adapter]','exec'),m.__dict__);m.main()
