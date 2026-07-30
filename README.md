# System-Aware HPO Phenotyping and Bayesian Candidate Ranking

This repository contains the core implementation of a data-driven disease--symptom graph and a system-aware Bayesian candidate-ranking framework for phenotype-based diagnostic support.

The project is associated with the manuscript:

> **System-Aware Human Phenotype Ontology Phenotyping for Bayesian Candidate Disease Ranking**

The framework is designed to organize clinical symptoms, focus phenotype matching on the most relevant disease system, and rank candidate diseases using smoothed likelihood-ratio evidence. It is a research prototype for candidate prioritization and is not a clinical diagnostic device.

## What the project does

Given a clinical case or symptom description, the framework supports the following workflow:

1. Identify the disease system suggested by the chief complaint.
2. Extract and normalize symptoms using Human Phenotype Ontology (HPO) concepts and the project's local symptom representation.
3. Match case phenotypes to disease-associated symptoms.
4. Construct or update a disease--symptom graph from the available phenotype evidence.
5. Estimate smoothed positive likelihood-ratio evidence for candidate diseases.
6. Combine the evidence in a Bayesian-style scoring procedure and return a ranked candidate list.

The system is intended to reduce irrelevant phenotype comparisons and make candidate ranking more interpretable than an unstructured similarity search.

## Core components

The public codebase contains the core components used by the framework, including:

- disease--symptom graph construction and updating;
- HPO and LOCAL symptom encoding;
- LLM-assisted symptom matching and normalization;
- likelihood-ratio/Bayesian candidate scoring;
- candidate ranking utilities;
- tests for core functionality.

The exact module names may change as the project evolves. Please inspect the source tree and the test suite for the current executable entry points.

## Method overview

For a disease `d` and phenotype `h`, the implementation estimates phenotype evidence from observed disease and non-disease counts. A Beta--Binomial prior is used to stabilize estimates for sparse phenotypes. The resulting positive likelihood-ratio terms are combined across the phenotypes retained after system-aware filtering. The output is a ranked list of candidate diseases rather than a definitive diagnosis.

The manuscript evaluates the framework using retrospective critical-care data from MIMIC-IV and eICU-CRD, with an internal evaluation and an external-dataset evaluation. Those patient-level data are not included in this repository.

## Data access and privacy

MIMIC-IV and eICU-CRD are controlled-access clinical datasets. They must not be uploaded to this repository, copied into issue attachments, or redistributed through public storage. Eligible researchers should obtain access through the official PhysioNet procedures and comply with the applicable data-use agreements.

Do not commit any of the following:

- patient-level MIMIC-IV or eICU-CRD files;
- identifiers, dates, free-text notes, or row-level extracts;
- credentials, access tokens, API keys, or local absolute paths;
- intermediate files that could enable patient re-identification.

Only non-identifying aggregate outputs, synthetic examples, configuration templates, and source code should be published.

## Reproducing the study

After obtaining authorized access to the required datasets:

1. Clone this repository and create the documented software environment.
2. Configure local dataset paths outside the repository.
3. Run the cohort-construction and preprocessing scripts.
4. Run HPO extraction, system-aware filtering, graph construction/update, and candidate ranking.
5. Run the MIMIC internal evaluation, eICU external evaluation, and comparator experiments.
6. Generate aggregate metrics, tables, and figures from the saved non-identifying outputs.

For a complete reproduction package, the repository should also provide experiment-specific preprocessing scripts, fixed configuration files, comparator code, figure-generation scripts, aggregate source data, and a dependency lockfile. These materials should be added only when they have been tested against the final manuscript results.

## Reproducibility and manuscript mapping

Use the companion documents in this repository or in the submission package:

- `CODE_TO_MANUSCRIPT.md` maps methods, experiments, figures, and tables to code and artifacts.
- `DATA_AVAILABILITY_AND_ACCESS.md` provides the controlled-access data statement.
- `REPRODUCTION_CHECKLIST.md` lists the items required before claiming full reproduction.
- `REPOSITORY_LAYOUT.md` gives a recommended project structure.

Every reported result should be traceable as:

```text
manuscript figure/table -> aggregate source file -> evaluation script
                         -> configuration -> authorized dataset
```

## Scientific scope and limitations

This repository supports research on phenotype representation, disease--symptom graph updating, and candidate disease prioritization. The framework does not replace clinician judgment, formal diagnostic criteria, laboratory testing, imaging, or prospective clinical validation. Retrospective database evaluations may contain coding bias, missingness, selection bias, and institution-specific documentation patterns.

The reported rankings should therefore be interpreted as technical feasibility evidence and candidate prioritization, not as proof of clinical diagnostic accuracy or patient benefit.

## Citation

If you use this code, please cite the associated manuscript and the original dataset publications. Add the final DOI and versioned software citation here after publication. Do not insert an unverified DOI or repository record.

## Contact

For questions about the method, code, or access to non-identifying aggregate materials, contact the corresponding author listed in the manuscript.

## License

Add the project's actual license here before publication. If no license has been selected, do not imply that the code may be freely reused; choose and commit a license file first.
