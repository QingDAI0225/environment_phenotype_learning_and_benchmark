import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TaxonomyOOF(unittest.TestCase):
    def test_partial_folds_cannot_be_combined_with_a_pooled_table(self):
        source = ROOT / "results/model_results/ont_taxonomy_full_depth/performance"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "performance"
            shutil.copytree(source, dest)
            command = [sys.executable, str(ROOT / "reproduce.py"), "taxonomy-oof",
                       "--root", str(root), "--allow-pooled"]
            subprocess.run(command, check=True, capture_output=True)
            table = dest / "elastic_net_species_oof_predictions.tsv"
            before = table.read_bytes()
            with table.open(newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            directory = root / "elastic_net/species_level/environment_prediction/multinomial_elastic_net_nested_outerfold"
            directory.mkdir(parents=True)
            with (directory / "fold_1_selected_prediction_probabilities.tsv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(row for row in rows if row["fold"] == "1")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing outer folds [2, 3, 4, 5, 6]", result.stderr)
            self.assertEqual(before, table.read_bytes())
