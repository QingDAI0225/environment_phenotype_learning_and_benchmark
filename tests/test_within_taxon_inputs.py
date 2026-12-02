from collections import defaultdict
import csv
import fcntl
import gzip
import json
from math import fsum
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "within_taxon"
sys.path.insert(0, str(SOURCE))
import run
from report import validated_scores


class WithinTaxonInputs(unittest.TestCase):
    def test_reported_null_means_use_each_permutations_chance_level(self):
        results = SOURCE.parent / "results/within_taxon"
        values = defaultdict(list)
        with gzip.open(results / "per_taxon_null.tsv.gz", "rt") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                values[row["taxid"], row["representation"]].append(
                    float(row["balanced_accuracy"]) - 1 / int(row["n_environments"]))
        for row in run.read(results / "per_taxon_results.tsv"):
            for rep in ("evo2", "tnf"):
                scores = values.pop((row["taxid"], rep))
                self.assertEqual(len(scores), 5000)
                self.assertAlmostEqual(fsum(scores) / len(scores), float(row[f"{rep}_null_mean_ba_minus_chance"]))
        self.assertFalse(values)

    def test_resume_uses_current_features_and_project_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, kraken, here = root / "work", root / "classifications", root / "scripts"
            kraken.mkdir()
            here.mkdir()
            for name in ("planner.py", "joint.py", "probe.py", "features.py", "run.py"):
                shutil.copyfile(SOURCE / name, here / name)
            envs = run.joint.plan_code.ENV_ORDER
            group = dict(taxid="1", cohort="panel", taxon_name="Test group", rank="G", n_exact_reads=200,
                         environments=",".join(envs), train_reads_per_environment=10,
                         test_reads_per_environment=5, n_outer_splits=8)
            run.write(here / "inputs/groups.tsv", [group])
            reads = [f"read{i:06d}" for i in range(1, 6)]
            for i, rid in enumerate(reads):
                np.save(root / f"{rid}.npy", np.arange(4096, dtype="float32") + i)
            assets, metadata = [], []
            for i in range(40):
                sid = f"sample{i}"
                metadata.append(dict(biosample_accession=sid, source_bioproject_accession=f"project{i}",
                                     environment=envs[i % 5]))
                with gzip.open(kraken / f"{sid}.kraken.tsv.gz", "wt") as f:
                    f.writelines(f"C\t{rid}\t1\n" for rid in reads)
                (root / f"{sid}.fasta").write_text("".join(f">{rid}\n{'ACGT'*1000}\n" for rid in reads))
                for rid in reads:
                    path = root / f"{rid}.npy"
                    assets.append(dict(biosample_accession=sid, embedding_path=str(path), sha256=run.sha(path)))
            manifest, core = root / "assets.tsv", root / "metadata/core_samples.tsv"
            run.write(core, metadata)
            run.write(manifest, assets)
            env = dict(ASSET_MANIFEST=str(manifest), SOURCE_FASTAS=str(root))
            with patch.dict(os.environ, env), patch.multiple(run, OUT=work, FIT_ROOT=work/"units",
                    HERE=here, CLEAN=root, KRAKEN=root, N_PERM=2):
                run.prepare()
                protocol = run.prepared_protocol()
                with patch.object(run.np, "save", side_effect=AssertionError("unexpected rebuild")):
                    run.prepare()
                run.write(manifest, assets[1:])
                with self.assertRaisesRegex(ValueError, "missing 1 selected reads"):
                    run.prepare()
                self.assertFalse((work / "PREPARE_COMPLETE.json").exists())
                path = root / f"{reads[0]}.npy"
                np.save(path, np.arange(4096, 0, -1, dtype="float32"))
                run.write(manifest, assets)
                with self.assertRaisesRegex(ValueError, "Embedding checksum"):
                    run.prepare()
                for asset in assets:
                    if asset["embedding_path"] == str(path):
                        asset["sha256"] = run.sha(path)
                run.write(manifest, assets)
                run.prepare()
                self.assertNotEqual(run.prepared_protocol(), protocol)
                run.maps(1)
                _, _, original, _ = run.inputs()
                entries, audit = run.load_maps(original)
                unit = work / "units/tnf/0001"
                matrix_path = work / "tnf_canonical_4mer.npy"
                matrix_bytes = matrix_path.read_bytes()
                matrix_sha = run.sha(matrix_path)
                np.save(matrix_path, np.zeros_like(np.load(matrix_path)))
                with self.assertRaisesRegex(ValueError, "feature matrix checksum"):
                    run.run_unit(1, "tnf")
                self.assertFalse((unit / "COMPLETE.json").exists())
                matrix_path.write_bytes(matrix_bytes)
                run.run_unit(1, "tnf")
                receipt = (unit / "COMPLETE.json").read_bytes()
                self.assertEqual(json.loads(receipt)["feature_matrix_sha256"], matrix_sha)
                matrix_path.write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "feature matrix checksum"):
                    run.run_unit(1, "tnf")
                matrix_path.write_bytes(matrix_bytes)
                def check_locks(directory, *args):
                    for path in (work, directory):
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            with self.assertRaises(BlockingIOError):
                                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        finally:
                            os.close(fd)
                with patch.object(run, "_fit_unit", side_effect=check_locks) as locked_fit:
                    run.run_units(range(1, 3), "tnf")
                    self.assertEqual(locked_fit.call_count, 2)
                run.run_unit(1, "tnf")
                self.assertEqual((unit / "COMPLETE.json").read_bytes(), receipt)
                prior = json.loads(receipt)
                prior.pop("feature_matrix_sha256")
                run.dump(unit / "COMPLETE.json", prior)
                original_labels = run.digest(entries[0]["mapping"])
                with self.assertRaisesRegex(ValueError, "prepared feature matrix"):
                    validated_scores(unit, "tnf", 1, {"1"}, run.prepared_protocol(), original_labels, matrix_sha)
                run.run_unit(1, "tnf")
                validated_scores(unit, "tnf", 1, {"1"}, run.prepared_protocol(), original_labels, matrix_sha)
                receipt = (unit / "COMPLETE.json").read_bytes()
                entries[0]["mapping"], entries[1]["mapping"] = entries[1]["mapping"], entries[0]["mapping"]
                run.dump(work / "maps.json", entries)
                audit["maps_sha256"] = run.sha(work / "maps.json")
                run.dump(work / "MAPS_COMPLETE.json", audit)
                labels = run.digest(entries[0]["mapping"])
                with self.assertRaisesRegex(ValueError, "current project labels"):
                    validated_scores(unit, "tnf", 1, {"1"}, run.prepared_protocol(), labels, matrix_sha)
                run.run_unit(1, "tnf")
                validated_scores(unit, "tnf", 1, {"1"}, run.prepared_protocol(), labels, matrix_sha)
                self.assertNotEqual((unit / "COMPLETE.json").read_bytes(), receipt)
                metadata[0]["environment"], metadata[1]["environment"] = (metadata[1]["environment"],
                                                                          metadata[0]["environment"])
                run.write(core, metadata)
                run.prepare()
                _, _, updated, _ = run.inputs()
                with self.assertRaisesRegex(ValueError, "current planning inputs"):
                    run.load_maps(updated)
                run.maps(1)
                self.assertNotEqual(run.load_maps(updated)[1]["plan_inputs_sha256"], audit["plan_inputs_sha256"])
