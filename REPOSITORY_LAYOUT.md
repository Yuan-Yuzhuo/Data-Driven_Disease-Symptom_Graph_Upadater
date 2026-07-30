# Recommended Repository Layout

```text
.
|-- README.md
|-- README_REPRODUCIBILITY.md
|-- CODE_TO_MANUSCRIPT.md
|-- DATA_AVAILABILITY_AND_ACCESS.md
|-- REPRODUCTION_CHECKLIST.md
|-- requirements.txt              # generated from actual imports
|-- environment.yml               # optional alternative
|-- configs/
|-- src/                          # core framework
|-- data_processing/              # scripts only; no patient data
|-- experiments/
|-- figures/
|-- results_aggregate/            # non-identifying CSV/JSON only
|-- tests/
`-- LICENSE
```

The folder names are recommendations. Preserve existing project conventions when integrating these documents, but keep the data-access and reproducibility statements visible from the top-level `README.md`.
