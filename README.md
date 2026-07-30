# Reproducibility Guide

This repository contains the core implementation of the system-aware HPO phenotyping and Bayesian candidate-ranking framework described in the manuscript.

## Scope of the public code

The public code covers the disease--symptom graph, HPO/LOCAL symptom encoding, LLM-assisted symptom matching, likelihood-ratio/Bayesian candidate ranking, and associated unit tests. It is intended to document and verify the core method.

The repository is not a redistribution of patient-level clinical data and should not be described as a complete one-click reproduction package unless the experiment-specific preprocessing, configuration, evaluation, and figure-generation scripts have also been added.

## Restricted clinical data

The study uses MIMIC-IV and eICU-CRD records. These patient-level datasets are controlled-access resources and are not included in this repository. Eligible researchers must obtain access through the official PhysioNet procedures and comply with the applicable data-use agreements. Do not commit raw records, row-level extracts, identifiers, or re-identifiable intermediate files.

## Reproduction workflow after authorized access

1. Obtain authorized access to MIMIC-IV and/or eICU-CRD.
2. Record the dataset release, access date, cohort definition, and software environment in the run configuration.
3. Run the cohort-construction and de-identification-safe preprocessing workflow.
4. Run HPO extraction, system-aware filtering, graph construction/update, and Bayesian candidate ranking.
5. Run the internal MIMIC evaluation, external eICU evaluation, and comparator experiments.
6. Generate the manuscript figures and tables from saved aggregate outputs.
7. Preserve run configuration, package versions, random seeds, aggregate outputs, and logs.

## What may be committed

- Source code and tests;
- preprocessing and cohort-definition scripts that do not contain patient data;
- configuration files with local data paths removed;
- aggregate metrics and figure source data that cannot identify patients;
- plotting scripts and environment metadata;
- documentation mapping code to manuscript sections and figures.

## What must not be committed

- MIMIC-IV or eICU-CRD patient-level files;
- patient identifiers, dates, free-text notes, or row-level extracts;
- credentials, API keys, access tokens, or local absolute paths;
- intermediate files that could enable patient re-identification.

## Reproducibility statement

The repository provides the core implementation and reproducibility documentation for the proposed framework. Patient-level MIMIC-IV and eICU-CRD data cannot be redistributed; authorized researchers may obtain them through the official access procedures and rerun the documented workflow.
