# Hospital Mortality Prediction with Incomplete Clinical Data

Kleman Roy Senyahan
College of Natural Sciences, The University of Texas at Austin

Code for the AI in Healthcare high-risk project: protected routing at hour 24, lab-only landmark updates at hours 24/48/72, and constrained explanations of supplied predictions.

This repository contains source code, a cleared analysis notebook, and feature schema configuration. Generated outputs, frozen result evidence, patient data, fitted models, credentials, and local environment files are excluded. Dependency requirement lists are included to support installation.

## Code layout

- `src/features.py`: landmark eligibility, timestamp-safe laboratory summaries, local audited design loading.
- `src/benchmark_models.py`, `context_preprocessor.py`, `expanded_models.py`: train-only transforms, neural network, and group-consistent laboratory masking.
- `src/models.py`, `training.py`: final nine-candidate budget and five-outer/three-inner stratified model/ensemble selection.
- `src/routing.py`: known-availability gate and training-derived global/protected alert thresholds.
- `src/evaluation.py`, `results.py`, `figures.py`: metrics, fold aggregation, and chart construction.
- `src/attributions.py`: approximate grouped probability-scale Shapley contributions.
- `src/predict.py`: synthetic inference using existing local frozen models.
- `src/explanations.py`, `build_demo.py`: constrained packet construction, saved response validation, and offline synthetic demo assembly.
- `Final_Analysis.ipynb`: analysis notebook with execution outputs cleared.

All Python functions include purpose/input/output documentation, with inline comments explaining important methodological decisions.

## Run locally

Install `requirements-results.txt` for result reconstruction, or `requirements-notebook.txt` for interactive Jupyter use. Model inference/training also needs `requirements-training.txt`.

The analysis needs the authorized local `evidence/` folder from the completed project code package. It is deliberately not committed. Copy that folder into this checkout locally, then run:

```sh
./run.sh results
```

Or open `Final_Analysis.ipynb` and run all cells, leaving optional training and private-cache checks disabled. Results are written to the ignored `outputs/` folder. Exact original report figures are local evidence assets; recreated charts are generated from local aggregates.

For model/cache verification, set `ASSIGNMENT7_MORTALITY_ROOT` to the original local mortality workspace and use the original compatible training environment:

```sh
./run.sh verify
./run.sh infer
./run.sh train --output /path/to/new_private_run --variants context full_vitals
```

`ASSIGNMENT7_PYTHON` may point to an existing compatible Python executable. Full retraining starts from audited feature caches and writes to a new private directory. The original raw-table extraction and completed study remain in the local project history. Do not commit private inputs or generated training artifacts.

## Scope

All calculations run locally. No script automatically calls ChatGPT or uploads data. The explanation workflow validates explicitly imported saved responses; generating new explanations requires a separate interaction. The offline demo displays saved outputs.

The target is subsequent recorded hospital death after each landmark through discharge from the same admission. AP means average precision. Headline metrics average outer folds; pooled counts are a different summary. Later landmarks use labs only. These exploratory results inherit prior project-level exposure to the patients and do not establish clinical usefulness or untouched external validation.
