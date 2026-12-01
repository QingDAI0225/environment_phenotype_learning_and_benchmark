"""Write the ONT read-ID tables used for training and testing at each depth."""
import argparse
import gzip
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(os.environ.get("BENCHMARK_WORKSPACE", "."))
    parser.add_argument("--output-dir", type=Path, default=workspace / "embedding_results/method_benchmark_data_20260503/analyses/ont_read_subsets")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[1] / "metadata/ont_read_subsets"
    for name in ("subsets_nine.tsv", "subsets_2000.tsv"):
        with NamedTemporaryFile(dir=out, delete=False) as target:
            temp = Path(target.name)
            try:
                with gzip.open(source / (name + ".gz"), "rb") as reader:
                    shutil.copyfileobj(reader, target)
                target.close()
                temp.replace(out / name)
            finally:
                temp.unlink(missing_ok=True)
        print(out / name)


if __name__ == "__main__":
    main()
