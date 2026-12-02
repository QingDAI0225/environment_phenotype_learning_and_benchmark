"""Run with the taxonomy ABMIL environment using python -m unittest discover -s tests."""
import csv
import gzip
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PANEL = Path("pacbio_validation/external_test")
LABELS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class PacBioReproduction(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.panel = self.workspace / PANEL
        self.raw = self.panel / "taxonomy/reports"
        self.raw.mkdir(parents=True)
        self.models = self.workspace / "fullcore_models"

    def invoke(self, script, *args, check=True):
        env = dict(os.environ, BENCHMARK_WORKSPACE=str(self.workspace), BENCHMARK_FULLCORE=str(self.models))
        return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], env=env,
                              cwd=ROOT, capture_output=True, text=True, check=check)

    def test_sampling_resume(self):
        row = dict(panel="typical", environment="soil", bioproject="P", biosample="S", run="R")
        manifest = self.workspace / "runs.tsv"
        write_table(manifest, [row])
        fastq = self.workspace / "typical/soil/P/S/R.fastq.gz"
        fastq.parent.mkdir(parents=True)
        out = self.workspace / "sampled"
        args = ("pacbio_validation/scripts/sample_fastq_fragments.py", "--manifest", manifest,
                "--task-id", 1, "--download-root", self.workspace, "--out-dir", out,
                "--reads-per-run", 1, "--fragment-len", 4, "--resume")
        fastq.write_bytes(gzip.compress(b"@r\nAAAA\n+\nIIII\n", mtime=0))
        self.assertIn("[OK]", self.invoke(*args).stdout)
        self.assertIn("[SKIP]", self.invoke(*args).stdout)
        (out / "R.selection.tsv").unlink()
        self.assertIn("[OK]", self.invoke(*args).stdout)
        self.assertIn("[OK]", self.invoke(*args, "--seed", 19).stdout)
        fastq.write_bytes(gzip.compress(b"@r\nCCCC\n+\nIIII\n", mtime=0))
        self.assertIn("[OK]", self.invoke(*args, "--seed", 19).stdout)
        self.assertEqual((out / "R.fragments.fasta").read_text().splitlines()[-1], "CCCC")

    def test_rescore_rejects_wrong_project(self):
        config = json.loads((ROOT / "pacbio_validation/scripts/external_benchmark/config.json").read_text())
        groups = read_table(ROOT / config["evaluation_groups"])
        groups[0]["bioproject"] = "wrong-project"
        path = self.workspace / "groups.tsv"
        write_table(path, groups)
        config["evaluation_groups"] = str(path)
        config_path = self.workspace / "config.json"
        config_path.write_text(json.dumps(config))
        output = self.workspace / "scores"
        result = self.invoke("reproduce.py", "pacbio", "--config", config_path, "--output-root", output, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(groups[0]["biosample"] + ": conflicting or missing BioProject", result.stderr)
        self.assertFalse(output.exists())

    def test_custom_predictions_by_sample(self):
        from pacbio_validation.scripts.external_benchmark.run import prediction_batches

        groups = {"a": {"environment": "gut", "evaluation_panel": "typical"},
                  "b": {"environment": "soil", "evaluation_panel": "challenging"},
                  "c": {"environment": "marine", "evaluation_panel": "excluded"}}
        keys = [("model", 5, rep, 1) for rep in (1, 2)]
        rows = []
        for sample, group in groups.items():
            label = group["environment"].capitalize()
            for rep in (1, 2):
                prediction = label if rep == 1 else "Freshwater"
                rows.append(dict(method="model", depth=5, replicate=rep, model_replication=1,
                                 biosample_accession=sample, panel=group["evaluation_panel"],
                                 true_label=label, predicted_label=prediction,
                                 **{"prob_" + cl: int(cl == prediction) for cl in LABELS}))

        def score(data):
            path = self.workspace / "predictions.tsv"
            write_table(path, data)
            return {key: values.tolist() for key, values in prediction_batches(
                path, groups, keys, ("replicate", "model_replication"), "panel", None, False)}

        reference = score(rows)
        self.assertEqual(reference, score(list(reversed(rows[:4]))))
        self.assertEqual(reference, score(rows[:-1]))
        for data, message in [(rows[1:], "Missing prediction for a"), (rows + [rows[0]], "Duplicate prediction"),
                              (rows + [rows[-1]], "Duplicate prediction"), (rows[::2], "Missing depth/replicate"),
                              (rows + [dict(rows[0], biosample_accession="other")], "Unknown BioSample"),
                              ([*rows[:-1], dict(rows[-1], prob_Gut=1)], "Invalid probabilities")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                score(data)

    def test_refit_and_inference_on_changing_reports(self):
        core_reports = self.workspace / "core_reports"
        core_reports.mkdir()
        core = [{"biosample_accession": label, "run_accession": label, "environment": label,
                 "source_bioproject_accession": label, "benchmark_project_id": label} for label in LABELS]
        classified = "100\t2000\t0\tR\t1\troot\n100\t2000\t2000\tG\t2\tgenus\n"
        empty = "100\t2000\t2000\tU\t0\tunclassified"
        for sample in core:
            (core_reports / (sample["biosample_accession"] + ".report.tsv")).write_text(classified)
        core_meta = self.workspace / "core.tsv"
        write_table(core_meta, core)
        panel_meta = self.panel / "fragment_manifest.tsv"
        write_table(panel_meta, core[:2])
        first, second = [self.raw / (row["biosample_accession"] + ".report.tsv") for row in core[:2]]
        first.write_text(classified)
        second.write_text(empty)
        converted = self.panel / "abmil_reports"
        self.invoke("fullcore_refit/convert_abmil_rank_reports.py", "--source-reports", self.raw,
                    "--panel-metadata", panel_meta, "--out-dir", converted)
        candidate = dict(prevalence_min_samples=1, embedding_dim=4, attention_hidden_dim=4,
                         attention_type="standard", classifier_head_type="linear", classifier_hidden_dim=0,
                         dropout=0, learning_rate=.001, weight_decay=0, training_epochs=1)
        tasks = self.workspace / "tasks.tsv"
        write_table(tasks, [dict(task_id=1, member_id="fold01_seed01", source_outer_fold=1, seed=1729,
                                 selected_refit_epoch=1, modality="taxonomy", rank="genus",
                                 candidate_json=json.dumps(candidate))])
        refit = ("fullcore_refit/attention_member.py", "--modality", "taxonomy", "--method-name", "taxonomy_abmil_genus",
                 "--task-manifest", tasks, "--task-id", 1, "--core-metadata", core_meta, "--core-reports", core_reports,
                 "--panel-metadata", panel_meta, "--panel-reports", self.raw, "--out-root", self.models, "--device", "cpu")
        infer = (PANEL / "infer_taxonomy_abmil.py", "--rank", "genus", "--task-id", 1)
        member = Path("taxonomy_abmil_genus/members/member_fold01_seed01")
        model_output = self.models / member
        predictions = self.panel / member / "predictions.tsv"
        empty_list = predictions.with_name("empty_taxonomy_bags.tsv")
        self.invoke(*refit)
        second.unlink()  # This sample has only its verified converted report.
        self.invoke(*infer)
        self.assertEqual(predictions.read_bytes(), (model_output / "predictions.tsv").read_bytes())
        self.assertEqual([r["biosample_accession"] for r in read_table(empty_list)], [LABELS[1]])
        first.write_text(empty)
        self.invoke(*infer)
        for row in read_table(predictions):
            self.assertEqual([float(row["prob_" + label]) for label in LABELS], [0.2] * 5)
        first.write_text(classified)
        second.write_text(classified)
        self.invoke(*infer)
        self.assertFalse(empty_list.exists())
        self.assertEqual(json.loads(predictions.with_name("COMPLETE.json").read_text())["n_empty_bags"], 0)
        first.write_text(empty)
        second.write_text(empty)
        self.invoke(*refit)
        self.assertEqual(read_table(model_output / "high_attention_taxa.tsv"), [])
        self.assertEqual([r["n_instances"] for r in read_table(model_output / "attention_diagnostics.tsv")], ["0", "0"])


if __name__ == "__main__":
    unittest.main()
