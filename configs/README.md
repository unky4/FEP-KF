# Local configuration

Subject-specific settings are kept out of the repository. Each file below is optional and
git-ignored; copy the `*.example*` template, remove the `.example` part of the name and fill it in.

| File | Used by | Content |
|---|---|---|
| `fmri_preprocess_overrides.tsv` | `scripts/run_fmri_preprocess.sh` | per-subject options for `fep-kf fmri-preprocess` (`--flipz`, `--com`, `--prealign`) |
| `onset_corrections.tsv` | `fep-kf fmri-regressors` | per-subject onset shifts (s) for scanner logs with irregular pulse logging |
| `local.mk` | `Makefile` | `LEAVE_OUT`: subject IDs left out in the robustness fit (`make robustness`) |
