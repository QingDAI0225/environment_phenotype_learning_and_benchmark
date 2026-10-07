from __future__ import annotations

from typing import Any


WAVE_SIZES_BY_MODALITY = {
    "embedding": (8,) + (4,) * 12,
    "taxonomy": (8, 4, 4, 4, 4, 4),
}
REPLICATION_TOP_K = 5
REPLICATION_SEED_INDICES = (2, 3)
PCA_DIMS = (0, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048)


def wave_sizes_for(modality: str) -> tuple[int, ...]:
    try:
        return WAVE_SIZES_BY_MODALITY[modality]
    except KeyError as exc:
        raise ValueError(f"Unsupported modality: {modality}") from exc


def total_trials_for(modality: str) -> int:
    return sum(wave_sizes_for(modality))


def candidate_from_params(params: dict[str, object], modality: str) -> dict[str, object]:
    if modality == "embedding":
        layers = int(params["encoder_num_layers"])
        head = str(params["classifier_head_type"])
        use_weight_decay = bool(params["use_weight_decay"])
        return {
            "pca_dim": int(params["pca_dim"]),
            "pooling_type": str(params["pooling_type"]),
            "encoder_hidden_dim": int(params["encoder_hidden_dim"]),
            "encoder_num_layers": layers,
            "encoder_residual_mode": (
                str(params["encoder_residual_mode"]) if layers >= 2 else "none"
            ),
            "encoder_layer_norm": bool(params["encoder_layer_norm"]),
            "attention_hidden_dim": int(params["attention_hidden_dim"]),
            "classifier_head_type": head,
            "classifier_hidden_dim": (
                int(params["classifier_hidden_dim"]) if head != "linear" else 0
            ),
            "dropout": float(params["dropout"]),
            "learning_rate": float(params["learning_rate"]),
            "weight_decay": float(params["weight_decay"]) if use_weight_decay else 0.0,
            "training_epochs": 150,
            "standardize_input": True,
        }
    if modality == "taxonomy":
        head = str(params["classifier_head_type"])
        use_weight_decay = bool(params["use_weight_decay"])
        return {
            "prevalence_min_samples": 1,
            "embedding_dim": int(params["embedding_dim"]),
            "attention_hidden_dim": int(params["attention_hidden_dim"]),
            "attention_type": str(params["attention_type"]),
            "classifier_head_type": head,
            "classifier_hidden_dim": (
                int(params["classifier_hidden_dim"]) if head == "mlp" else 0
            ),
            "dropout": float(params["dropout"]),
            "learning_rate": float(params["learning_rate"]),
            "weight_decay": float(params["weight_decay"]) if use_weight_decay else 0.0,
            "training_epochs": 150,
        }
    raise ValueError(f"Unsupported modality: {modality}")


def suggest_candidate(trial: Any, modality: str) -> dict[str, object]:
    if modality == "embedding":
        layers = trial.suggest_int("encoder_num_layers", 1, 3)
        head = trial.suggest_categorical(
            "classifier_head_type", ["linear", "mlp", "residual"]
        )
        use_weight_decay = trial.suggest_categorical(
            "use_weight_decay", [False, True]
        )
        trial.suggest_categorical("pca_dim", list(PCA_DIMS))
        trial.suggest_categorical("pooling_type", ["attention", "attention_gated"])
        trial.suggest_int("encoder_hidden_dim", 128, 512, step=32)
        if layers >= 2:
            trial.suggest_categorical("encoder_residual_mode", ["none", "residual"])
        trial.suggest_categorical("encoder_layer_norm", [False, True])
        trial.suggest_int("attention_hidden_dim", 64, 256, step=32)
        if head != "linear":
            trial.suggest_int("classifier_hidden_dim", 64, 256, step=32)
        trial.suggest_float("dropout", 0.0, 0.30, step=0.05)
        trial.suggest_float("learning_rate", 5e-4, 4e-3, log=True)
        if use_weight_decay:
            trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    elif modality == "taxonomy":
        head = trial.suggest_categorical(
            "classifier_head_type", ["linear", "mlp"]
        )
        use_weight_decay = trial.suggest_categorical(
            "use_weight_decay", [False, True]
        )
        trial.suggest_int("embedding_dim", 16, 96, step=16)
        trial.suggest_int("attention_hidden_dim", 16, 96, step=16)
        trial.suggest_categorical("attention_type", ["standard", "gated"])
        if head == "mlp":
            trial.suggest_int("classifier_hidden_dim", 16, 96, step=16)
        trial.suggest_float("dropout", 0.0, 0.30, step=0.05)
        trial.suggest_float("learning_rate", 3e-4, 4e-3, log=True)
        if use_weight_decay:
            trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    return candidate_from_params(dict(trial.params), modality)


def complexity_key(modality: str, candidate: dict[str, object]) -> tuple[object, ...]:
    if modality == "embedding":
        effective_dim = 4096 if int(candidate["pca_dim"]) == 0 else int(candidate["pca_dim"])
        return (
            effective_dim,
            int(candidate["encoder_hidden_dim"]),
            int(candidate["encoder_num_layers"]),
            int(candidate["attention_hidden_dim"]),
            str(candidate["classifier_head_type"]),
        )
    return (
        int(candidate["embedding_dim"]),
        int(candidate["attention_hidden_dim"]),
        str(candidate["classifier_head_type"]),
    )
