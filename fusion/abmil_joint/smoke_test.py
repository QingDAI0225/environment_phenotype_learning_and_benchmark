#!/usr/bin/env python3
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from common import build_vocabulary, load_candidates, make_taxonomy_bags, verify_completion, write_completion
from model import TaxonomyEmbeddingAttentionMIL
from run import estimator_specs, selection_key, train_taxonomy
from taxonomy_only import TaxonomyOnlyAttentionMIL, load_taxonomy_candidates


def main() -> None:
    here = Path(__file__).resolve().parent
    candidate = replace(load_candidates(here / "candidate_panel.tsv")[0], training_epochs=1)
    model = TaxonomyEmbeddingAttentionMIL(
        n_taxa=20, pca_dim=candidate.pca_dim, taxon_dim=candidate.taxon_dim,
        taxon_attention_dim=candidate.taxon_attention_dim, taxon_attention_type=candidate.taxon_attention_type,
        read_dim=candidate.read_dim, read_layers=candidate.read_layers,
        read_residual=bool(candidate.read_residual), read_layer_norm=bool(candidate.read_layer_norm),
        read_attention_dim=candidate.read_attention_dim, read_attention_type=candidate.read_attention_type,
        fusion_head=candidate.fusion_head, fusion_hidden_dim=candidate.fusion_hidden_dim,
        n_classes=5, dropout=candidate.dropout,
    )
    taxon_ids = torch.randint(0, 20, (3, 9)); counts = torch.rand(3, 9)
    mask = torch.ones(3, 9, dtype=torch.bool); reads = torch.rand(3, 32, candidate.pca_dim)
    fused, tax, read, tax_attention, read_attention = model(taxon_ids, counts, mask, reads)
    assert fused.shape == tax.shape == read.shape == (3, 5)
    assert torch.allclose(fused, tax, atol=1e-7), "Residual fusion must initialize at taxonomy-only logits"
    assert torch.allclose(tax_attention.sum(1), torch.ones(3), atol=1e-6)
    assert torch.allclose(read_attention.sum(1), torch.ones(3), atol=1e-6)
    loss = torch.nn.functional.cross_entropy(fused, torch.tensor([0, 1, 2])); loss.backward()
    assert np.isfinite(float(loss))
    deep_candidate = replace(candidate, pca_dim=32, read_dim=128, read_layers=3, read_residual=1)
    deep_model = TaxonomyEmbeddingAttentionMIL(
        n_taxa=20, pca_dim=deep_candidate.pca_dim, taxon_dim=deep_candidate.taxon_dim,
        taxon_attention_dim=deep_candidate.taxon_attention_dim,
        taxon_attention_type=deep_candidate.taxon_attention_type,
        read_dim=deep_candidate.read_dim, read_layers=deep_candidate.read_layers,
        read_residual=True, read_layer_norm=True,
        read_attention_dim=deep_candidate.read_attention_dim,
        read_attention_type=deep_candidate.read_attention_type,
        fusion_head=deep_candidate.fusion_head,
        fusion_hidden_dim=deep_candidate.fusion_hidden_dim,
        n_classes=5, dropout=deep_candidate.dropout,
    )
    deep_output = deep_model(taxon_ids, counts, mask, torch.rand(3, 32, 32))[0]
    assert deep_output.shape == (3, 5)
    taxonomy_candidates = load_taxonomy_candidates(
        here.parent / "taxonomy_attention_mil" / "candidate_panel.tsv"
    )
    taxonomy_candidate = taxonomy_candidates[0]
    taxonomy_model = TaxonomyOnlyAttentionMIL(20, taxonomy_candidate)
    taxonomy_logits, taxonomy_weights = taxonomy_model(taxon_ids, counts, mask)
    assert taxonomy_logits.shape == (3, 5)
    assert torch.allclose(taxonomy_weights.sum(1), torch.ones(3), atol=1e-6)
    taxonomy_loss = torch.nn.functional.cross_entropy(
        taxonomy_logits, torch.tensor([0, 1, 2])
    )
    taxonomy_loss.backward()
    assert np.isfinite(float(taxonomy_loss))
    tiny_candidate = replace(taxonomy_candidate, training_epochs=1)
    environments = ["Freshwater", "Gut", "Marine", "Soil", "Wastewater"]
    tiny_bags = [
        {
            "ids": np.asarray([0, 1, 2], dtype=np.int64),
            "counts": np.asarray([1000, 700, 300], dtype=np.float32),
            "row": {"environment": environment},
        }
        for environment in environments
        for _ in range(2)
    ]
    _, tiny_probabilities = train_taxonomy(
        tiny_bags, tiny_bags, tiny_candidate, 17, 5, torch.device("cpu")
    )
    assert tiny_probabilities.shape == (10, 5)
    assert np.allclose(tiny_probabilities.sum(1), 1.0, atol=1e-6)
    specs = estimator_specs(load_candidates(here / "candidate_panel.tsv"), taxonomy_candidates)
    assert len(specs) == 86
    assert sum(spec["estimator_family"] == "fusion" for spec in specs) == 56
    assert sum(spec["estimator_family"] == "taxonomy_only" for spec in specs) == 30
    common_score = {
        "mean_macro_f1": 0.8, "mean_log_loss": 0.5, "capacity": 100,
        "training_epochs": 100, "pca_dim": 0, "candidate_id": "same",
    }
    assert selection_key({**common_score, "estimator_family": "fusion"})[0:2] == (-0.8, 0.5)
    assert selection_key({**common_score, "estimator_family": "taxonomy_only"}) < selection_key(
        {**common_score, "estimator_family": "fusion"}
    )
    synthetic_rows = [
        {"biosample_accession": "sample-1", "environment": "Gut",
         "species": {"11": ("retained", 7), "22": ("rare", 3)},
         "unclassified": 1500, "other_assigned": 490},
        {"biosample_accession": "sample-2", "environment": "Gut",
         "species": {"11": ("retained", 5)},
         "unclassified": 1700, "other_assigned": 295},
    ]
    vocabulary, _ = build_vocabulary(synthetic_rows, prevalence=2)
    species_bag = make_taxonomy_bags(synthetic_rows, vocabulary)[0]
    assert vocabulary == ["11"] and species_bag["tokens"] == ["11"]
    assert float(species_bag["counts"].sum()) == 7.0
    assert "UNCLASSIFIED" not in vocabulary and "OTHER_ASSIGNED" not in vocabulary
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary); artifact = directory / "artifact.txt"; artifact.write_text("valid\n")
        identity = {"test": "completion"}; write_completion(directory, identity, [artifact])
        verify_completion(directory, identity)
        artifact.write_text("other\n")
        try: verify_completion(directory, identity)
        except RuntimeError: pass
        else: raise AssertionError("Completion accepted modified same-size content")
    print("taxonomy_embedding_attention_mil smoke test passed")


if __name__ == "__main__": main()
