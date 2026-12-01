# Hospital 30-Day Readmission Prediction

ISE 543 • Spring 2026

Explore patient characteristics and compare classification models for 30-day hospital readmission. Includes original EDA and modeling notebooks, with saved outputs removed and cloud identifiers replaced by placeholders.

## Workflow

Data quality assessment, missing-value handling, categorical encoding, scaling, feature engineering, logistic regression, random forest, gradient boosting and SMOTE experiments. GCP Vertex AI is part of the coursework context. A successful deployed endpoint is not independently verified by this package.

## Use

Open eda.ipynb and model_experiments.ipynb in a notebook environment with the dependencies in requirements.txt. Supply the course training/test CSVs separately and configure your own GCP project and GCS bucket where placeholders appear. Review cells before running: some authenticate to Google Cloud and enable services. No cloud resources are created by downloading this repository.

## Review notes

This is the preserved coursework workflow, not a production clinical model. Some cleaning in the original modeling notebook occurs before the split; data-dependent medians and clipping thresholds should be learned on training data only. Post-discharge satisfaction measured after the prediction time must be excluded from an at-discharge model. A future revision should use a leakage-safe pipeline and a separate untouched test set. No performance score is promoted until these issues are resolved. Raw patient-level coursework data are not redistributed here.


[Download source and evidence package](hospital-readmission.zip)

[Browse model notebook](readmission_model_experiments.ipynb) · [Browse EDA](readmission_eda.ipynb)
