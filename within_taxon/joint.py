"""Project-consistent environment maps with joint nested-plan eligibility."""
from __future__ import annotations
from collections import defaultdict
import planner as plan_code
import probe as fit_code
SEED=17292901

def make_plan(pool: list[dict[str, str]], mapping: dict[str, str],
              keys: list[tuple[str, str]], require_all: bool = True) -> dict | None:
    taxa = defaultdict(list)
    for row in pool:
        taxa[(row["cohort"], row["taxid"])].append({**row, "environment": mapping[row["source_bioproject_accession"]]})
    result = {}
    for key in keys:
        cohort, taxid = key
        by_env = defaultdict(list)
        for row in taxa[key]:
            by_env[row["environment"]].append(row)
        selected = None
        for train_n, test_n in plan_code.DEPTH_GRID:
            options = {env: plan_code.candidate_options(rows, train_n, test_n,
                       f"{cohort}|{taxid}|{env}|{train_n}|{test_n}") for env, rows in by_env.items()}
            eligible = {env: choices for env, choices in options.items() if len(choices) >= 3}
            if len(eligible) >= 3:
                selected = train_n, test_n, eligible
                break
        if selected is None:
            if require_all:
                return None
            raise RuntimeError(f"Observed taxon has no plan: {key}")
        train_n, test_n, options = selected
        n_outer = min(10, *(len(choices) for choices in options.values()))
        splits = []
        for split in range(1, n_outer + 1):
            outer = {"train": [], "test": []}
            inner = defaultdict(lambda: {"train": [], "validation": []})
            for env, choices in sorted(options.items(), key=lambda item: plan_code.ENV_ORDER.index(item[0])):
                choice = choices[split - 1]
                for role in outer:
                    outer[role].extend(choice[role])
                for inner_index, (train, valid) in enumerate(choice["inner"], 1):
                    inner[inner_index]["train"].extend(train)
                    inner[inner_index]["validation"].extend(valid)
            fit_code.verify_disjoint(outer["train"], outer["test"], f"{key}/outer{split}")
            for index, roles in inner.items():
                fit_code.verify_disjoint(roles["train"], roles["validation"], f"{key}/inner{split}/{index}")
            splits.append((outer, dict(inner)))
        result[key] = {"train_n": train_n, "test_n": test_n,
                       "labels": sorted(options, key=plan_code.ENV_ORDER.index), "splits": splits}
    return result
