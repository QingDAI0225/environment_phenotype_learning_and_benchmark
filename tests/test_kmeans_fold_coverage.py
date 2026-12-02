import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluation.summarize_ont_benchmark import lda_prediction_paths
from kmeans_xgb.kmeans.aggregate_nested_cv import ROOT, aggregate, heldout_samples, read_fold, read_oof_predictions
from kmeans_xgb.shared.method_benchmark_common import read_tsv, write_tsv


class FoldCoverage(unittest.TestCase):
    def test_lda_requires_the_three_by_three_design(self):
        with TemporaryDirectory() as tmp:
            analyses = Path(tmp)
            root = analyses / "ont_kmeans_lda/replications"
            for codebook in range(1, 4):
                for lda in range(1, 4):
                    directory = root / f"codebook_{codebook}_lda_{lda}"
                    directory.mkdir(parents=True)
                    (directory / "outer_predictions.tsv").touch()
            self.assertEqual(len(lda_prediction_paths(analyses)), 9)
            (root / "codebook_3_lda_3").rename(root / "codebook_4_lda_1")
            with self.assertRaisesRegex(ValueError, r"missing .*codebook_3_lda_3.*unexpected .*codebook_4_lda_1"):
                lda_prediction_paths(analyses)

    def test_compare_candidate_trials_when_folds_have_no_search_settings(self):
        predictions = read_tsv(ROOT / "results/model_results/ont_kmeans_xgb/results/predictions.tsv")
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            for fold in range(1, 7):
                directory = output / f"outer_fold_{fold:02d}"
                rows = [r for r in predictions if r["outer_fold"] == str(fold)]
                write_tsv(directory / "predictions.tsv", rows, list(rows[0]))
                write_tsv(directory / f"fold_{fold}_selected_summary.tsv", [{"fold": fold}], ["fold"])
                candidates = [dict(outer_fold=fold, candidate_family="abundance", k=64, trial_id=i,
                                   tag="abundance_k64", feature_dim=64, inner_cv_folds=5,
                                   n_estimators=100, max_depth=i+1, learning_rate=.1, subsample=1,
                                   colsample_bytree=1, min_child_weight=1, reg_lambda=1, reg_alpha=0,
                                   gamma=0, validation_f1=fold*.1) for i in (1, 2)]
                path = directory / "candidate_fullcv.tsv"
                write_tsv(path, candidates if fold%2 else candidates[::-1], list(candidates[0]))
            self.assertEqual(len(read_oof_predictions(output)[0]), 150)
            for changed in (candidates[:1], [candidates[0], dict(candidates[1], max_depth=17)]):
                write_tsv(path, changed, list(candidates[0]))
                with self.assertRaisesRegex(ValueError, "six folds must use the same"):
                    read_oof_predictions(output)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing candidate search"):
                read_oof_predictions(output)

    def test_core_cannot_use_an_old_pool_after_a_fold_refit(self):
        models = ROOT / "results/model_results"
        source = models / "ont_kmeans_xgb/results/predictions.tsv"
        with TemporaryDirectory() as tmp:
            analyses = Path(tmp) / "embedding_results/method_benchmark_data_20260503/analyses"
            output = analyses / "ont_kmeans_xgb/results"
            output.mkdir(parents=True)
            pooled = output / "predictions.tsv"
            shutil.copyfile(source, pooled)
            rows, paths = read_oof_predictions(output)
            self.assertEqual(paths, [pooled])
            self.assertEqual(len(rows), 150)
            for fold in range(1, 7):
                directory = output / f"outer_fold_{fold:02d}"
                group = [r.copy() for r in rows if int(r["outer_fold"]) == fold]
                if fold == 1:
                    row = group[0]
                    old = row["predicted_label"]
                    label = "Soil" if old == "Gut" else "Gut"
                    row[f"prob_{old}"], row[f"prob_{label}"] = row[f"prob_{label}"], row[f"prob_{old}"]
                    row["predicted_label"] = label
                    row["correct"] = str(label == row["true_label"])
                    changed_sample = row["biosample_accession"]
                write_tsv(directory / "predictions.tsv", group, list(group[0]))
                write_tsv(directory / f"fold_{fold}_selected_summary.tsv", [{"fold": fold}], ["fold"])
                (directory / "search_inputs.json").write_text(json.dumps({"search": {"seed": 73}}))
                if fold == 1:
                    with self.assertRaisesRegex(ValueError, "missing.*outer_fold_02"):
                        read_oof_predictions(output)
            current, paths = read_oof_predictions(output)
            self.assertNotIn(pooled, paths)
            predicted = {r["biosample_accession"]: r["predicted_label"] for r in current}
            self.assertEqual(predicted[changed_sample], label)
            self.assertEqual(pooled.read_bytes(), source.read_bytes())

            # A completed pooled result is still on disk when six-fold aggregation fails.
            (output / "outer_fold_02/search_inputs.json").write_text(json.dumps({"search": {"seed": 17}}))
            with self.assertRaisesRegex(ValueError, "six folds must use the same"):
                aggregate(output)
            shutil.copytree(models / "ont_taxonomy_full_depth/performance",
                            analyses / "ont_taxonomy_full_depth/performance")
            env = dict(os.environ, BENCHMARK_WORKSPACE=tmp)
            for command in (["reproduce.py", "core"], ["evaluation/export_table_1.py"],
                            ["evaluation/summarize_core_oof_confusion.py"]):
                with self.subTest(script=command[0]):
                    result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env,
                                            text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("six folds must use the same", result.stderr)

    def test_label_and_probabilities_agree(self):
        source = ROOT / "results/model_results/ont_kmeans_xgb/results/predictions.tsv"
        rows = [row for row in read_tsv(source) if row["outer_fold"] == "1"]
        samples = heldout_samples()[1]
        with TemporaryDirectory() as temp:
            output = Path(temp)
            directory = output / "outer_fold_01"
            write_tsv(directory / "fold_1_selected_summary.tsv", [{"fold": "1"}], ["fold"])
            row = rows[0]
            label = "prob_" + row["predicted_label"]
            other = next(key for key in row if key.startswith("prob_") and key != label)
            for value, second in [(row[other], row[label]), ("nan", "0"), ("-0.01", "1.01"), ("0", "0")]:
                with self.subTest(value=value):
                    changed = [{**row, label: value, other: second}, *rows[1:]]
                    write_tsv(directory / "predictions.tsv", changed, list(row))
                    with self.assertRaisesRegex(ValueError, "probabilities"):
                        read_fold(output, 1, samples)

    def test_only_pool_the_six_heldout_folds(self):
        source = ROOT / "results/model_results/ont_kmeans_xgb/results/predictions.tsv"
        predictions = read_tsv(source)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            for fold, samples in sorted(heldout_samples().items()):
                directory = output / f"outer_fold_{fold:02d}"
                selected = {"fold": str(fold), "candidate_family": "abundance", "k": "64", "test_macro_f1": "0.8"}
                filename = f"fold_{fold}_selected_summary.tsv"
                rows = [row for row in predictions if row["outer_fold"] == str(fold)]
                if fold == 6:
                    with self.assertRaises(FileNotFoundError):
                        aggregate(output)
                    self.assertFalse((output / "predictions.tsv").exists())
                write_tsv(directory / filename, [selected], list(selected))
                (directory / "search_inputs.json").write_text(json.dumps({"search": {"seed": 73}}))
                if fold == 6:
                    with self.assertRaises(FileNotFoundError):
                        read_fold(output, fold, samples)
                    write_tsv(directory / "predictions.tsv", rows[:-1] + [rows[0]], list(rows[0]))
                    with self.assertRaisesRegex(ValueError, "held-out BioSamples"):
                        aggregate(output)
                    self.assertFalse((output / "predictions.tsv").exists())
                write_tsv(directory / "predictions.tsv", rows, list(rows[0]))
            aggregate(output)
            self.assertEqual(len(read_tsv(output / "predictions.tsv")), 150)
            self.assertEqual(read_tsv(output / "environment_prediction_summary.tsv")[0]["n_outer_folds"], "6")
