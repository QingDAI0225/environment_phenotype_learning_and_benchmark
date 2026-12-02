"""Exercise ABMIL bootstrap submission without a Slurm cluster."""
import csv
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "scheduler/site_examples/evo2_abmil/reference_source/environment_attention_optuna/submit.sh"


class BootstrapSubmission(unittest.TestCase):
    def test_retry_and_controller_recovery(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            binaries = workspace / "bin"
            binaries.mkdir()
            queue = workspace / "queue"
            queue.touch()
            calls = workspace / "calls"
            calls.touch()
            for name, body in {
                "python": "exit 0",
                "squeue": 'cat "$QUEUE"',
                "sbatch": ('if [[ "$*" == *"-J envAttCtl "* && -e "$FAIL_CTL" ]]; then exit 1; fi\n'
                           'echo "$*" >> "$CALLS"\nwc -l < "$CALLS"'),
            }.items():
                path = binaries / name
                path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
                path.chmod(0o755)
            env = dict(os.environ, BENCHMARK_WORKSPACE=directory, BENCHMARK_REPO=str(ROOT),
                       ENV_PATH=directory, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
                       OUT_DIR=str(workspace / "fold"), OUTER_FOLD="1", MODALITY="embedding",
                       CALLS=str(calls), QUEUE=str(queue), FAIL_CTL=str(workspace / "fail_ctl"))
            record = workspace / "fold.bootstrap_jobs.tsv"

            def submit(check=True):
                return subprocess.run(["bash", str(SUBMIT), "-A", "account", "-p", "gpu"],
                                      env=env, capture_output=True, text=True, check=check)

            def jobs():
                with record.open() as handle:
                    return {r["stage"]: r["job_id"] for r in csv.DictReader(handle, delimiter="\t")}

            Path(env["FAIL_CTL"]).touch()
            self.assertNotEqual(submit(check=False).returncode, 0)
            self.assertEqual(jobs(), {"init": "1", "controller": ""})
            Path(env["FAIL_CTL"]).unlink()
            queue.write_text("1 RUNNING None\n")
            submit()
            self.assertEqual(jobs(), {"init": "1", "controller": "2"})
            queue.write_text("1 RUNNING None\n2 PENDING Dependency\n")
            self.assertIn("[WAIT]", submit().stdout)
            self.assertEqual(len(calls.read_text().splitlines()), 2)
            queue.write_text("1 FAILED None\n2 PENDING DependencyNeverSatisfied\n")
            submit()
            self.assertEqual(jobs(), {"init": "3", "controller": "4"})
            self.assertIn("--dependency=afterok:3", calls.read_text().splitlines()[-1])
