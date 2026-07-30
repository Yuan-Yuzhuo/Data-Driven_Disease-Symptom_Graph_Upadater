# Pre-publication Reproducibility Checklist

- [ ] Add exact paths for the existing core modules and tests.
- [ ] Add cohort-construction and preprocessing scripts for MIMIC-IV and eICU-CRD.
- [ ] Remove all local absolute paths, credentials, tokens, and patient-level files.
- [ ] Add a configuration file with dataset paths supplied through environment variables.
- [ ] Add fixed random seeds and document nondeterministic components.
- [ ] Add the comparator implementation and its configuration.
- [ ] Add aggregate metric files and figure source data where permitted.
- [ ] Add scripts that regenerate Figures 1--12 and the reported tables.
- [ ] Add `requirements.txt`, `environment.yml`, or an equivalent lockfile based on the actual imports.
- [ ] Test the documented commands on a clean environment.
- [ ] Record the dataset release/access date and cohort counts.
- [ ] Update `CODE_TO_MANUSCRIPT.md` so no placeholder paths remain.
- [ ] Ensure the paper's Data Availability and Code Availability statements match this repository exactly.
