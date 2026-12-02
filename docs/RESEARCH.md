# Research and reproducibility

Oaklawn Studio is a personal academic research application. V3.4 removes the internal provider permission registry from prospective scoring. Technical safeguards remain in place, including frozen integrity and feature checks, pre-race timing, immutable prediction records and separate verification of outcomes. Earlier papers describe the procedures at the time of those studies.

- [Academic data admission](V2_RACING_FORM_ACADEMIC_AUTHORIZATION.md) and [source audit](V2_DATA_AUDIT.md) record which datasets entered the studies and on what basis.
- [Printed-form features](V2_RACING_FORM_FEATURES.md), [shared PDF and XML contract](V2_13D_SHARED_FORM_FEATURES.md) and the [historical feature dictionary](V2_FEATURE_DICTIONARY.md) define the inputs.
- [Reduced CatBoost study](V2_15C_REDUCED_MODEL_TRAINING.md), [shared-model freeze](V2_13F_SHARED_FORM_FREEZE.md) and [original form-model freeze](V2_12D_MODEL_FREEZE.md) document chronological validation and serialized model provenance.
- [Full-history model comparison](V2_MODEL_COMPARISON_REPORT.md) and [locked final evaluation](V2_FINAL_EVALUATION.md) document the retrospective benchmarks. Do not reopen the exhausted November?December 2023 test set.
- [Earlier academic baseline](ACADEMIC_MVP_BASELINE_TABNET_TRAINING_REPORT.md) and [multisource study](MULTISOURCE_TRAINING_REPORT.md) preserve the benchmark methods and aggregate results.

CatBoost 17 and the odds-free CatBoost 14 were validated on Equibase data. Independent DRF predictive performance remains unestablished. Studio refuses races outside the approved feature support or without a complete roster and verified pre-race timestamp. Official results are required for completed prospective evaluation.

The source code and aggregate methods are included here. Data, weights, row-level predictions, evidence and saved daily reports must be supplied separately. See [local data and artifacts](databases.md).
