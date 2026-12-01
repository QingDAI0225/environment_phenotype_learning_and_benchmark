#!/usr/bin/env python3
"""Use the shared five-method aggregator on accepted Evo2 ABMIL outputs.

The six depth-2000 fold links point to the already accepted full-depth units;
all nine lower-depth folders are the active original-source minimal extension.
No model is fitted or copied here.
"""
from __future__ import annotations

import os

import importlib.util
from pathlib import Path

PROJECT = Path(os.environ.get("PROJECT_ROOT", os.environ.get("BENCHMARK_WORKSPACE", ".")))
source = PROJECT / 'matched_training_ten_model/aggregate.py'
spec = importlib.util.spec_from_file_location('shared_matched_aggregate', source)
if spec is None or spec.loader is None:
    raise RuntimeError('Cannot import shared matched aggregator')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = PROJECT / 'embedding_results/method_benchmark_data_20260503/analyses/ont_evo2_depth/matched_10_train'
module.ROOTS['evo2_abmil'] = (root, '', 'ensemble_predictions.tsv')
module.main()
