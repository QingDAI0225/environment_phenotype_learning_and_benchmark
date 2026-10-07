"""Resume-safe Optuna waves matching the full-depth attention search."""
from __future__ import annotations

import optuna


def run_waves(study_path, study_name, identity_key, identity_value, wave_sizes,
              sampler_seed, suggest, evaluate):
    completed_total = 0
    for wave_index, wave_size in enumerate(wave_sizes):
        sampler = optuna.samplers.TPESampler(
            seed=sampler_seed + 1009 * wave_index,
            n_startup_trials=wave_sizes[0], multivariate=True, group=True,
            constant_liar=True,
        )
        study = optuna.create_study(
            study_name=study_name, storage=f"sqlite:///{study_path.resolve()}",
            direction="maximize", load_if_exists=True, sampler=sampler,
        )
        recorded = study.user_attrs.get(identity_key)
        if recorded not in (None, identity_value):
            raise RuntimeError("Optuna study identity mismatch")
        study.set_user_attr(identity_key, identity_value)
        pending = []
        for slot in range(wave_size):
            matches = [trial for trial in study.trials
                       if trial.user_attrs.get("wave_index") == wave_index + 1
                       and trial.user_attrs.get("proposal_slot") == slot]
            if len(matches) > 1:
                raise RuntimeError(f"Duplicate Optuna wave={wave_index + 1} slot={slot}")
            if matches:
                frozen = matches[0]
                if frozen.state not in (optuna.trial.TrialState.RUNNING,
                                        optuna.trial.TrialState.COMPLETE):
                    raise RuntimeError(f"Failed Optuna trial {frozen.number}")
                if "candidate" not in frozen.user_attrs:
                    raise RuntimeError(f"Unrecoverable Optuna proposal {frozen.number}")
                pending.append((frozen.number, frozen.user_attrs["candidate"], frozen.state))
            else:
                trial = study.ask()
                trial.set_user_attr("wave_index", wave_index + 1)
                trial.set_user_attr("proposal_slot", slot)
                candidate = suggest(trial)
                trial.set_user_attr("candidate", candidate)
                pending.append((trial.number, candidate, optuna.trial.TrialState.RUNNING))
        for number, candidate, state in pending:
            if state == optuna.trial.TrialState.COMPLETE:
                continue
            value, attrs = evaluate(number, candidate)
            for key, attr in attrs.items():
                study._storage.set_trial_user_attr(
                    study._storage.get_trial_id_from_study_id_trial_number(study._study_id, number),
                    key, attr,
                )
            study.tell(number, value)
        completed_total += wave_size
        if (len([trial for trial in study.trials
                 if trial.user_attrs.get("wave_index", 0) <= wave_index + 1
                 and trial.state == optuna.trial.TrialState.COMPLETE]) != completed_total):
            raise RuntimeError(f"Optuna wave {wave_index + 1} did not complete cleanly")
    return study
