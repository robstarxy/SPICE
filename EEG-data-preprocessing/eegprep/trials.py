"""Write the trial table of one subject."""

from eegprep.study import Study


def run(study: Study, subject: str) -> None:
    table = study.read_trials(subject)
    table.to_csv(study.settings.subject_dir(subject) / "trials.csv", index=False)
    study.settings.write_log(subject, "events", {
        "n_trials": len(table),
        "n_blocks": int(table["block"].nunique()),
        "n_missed": int(table["missed"].sum()),
    })
