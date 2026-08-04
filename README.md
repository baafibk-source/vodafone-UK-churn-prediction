# Customer Churn Prediction and Explainability — IBM Telco

Analytical pipeline for the MSc Business Analytics dissertation *Customer Churn Prediction and
Explainability in Telecommunications*, University of Greenwich, 2026.

The study compares three supervised classifiers spanning three modelling paradigms on the IBM
Watson Telco Customer Churn dataset, tunes the strongest by randomised search, and interprets it
with SHAP so that the drivers of churn can be read as behavioural mechanisms rather than as an
unexplained ranking.

## Results

Held-out test set, 1,409 records, real class proportions preserved.

| Model | ROC AUC | Recall (churn) | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression (SMOTE) | 0.8506 | 0.7914 | 0.5184 | 0.6265 | 0.7495 |
| Random Forest | 0.8504 | 0.7246 | 0.5442 | 0.6216 | 0.7658 |
| XGBoost (baseline) | 0.8500 | 0.7888 | 0.5194 | 0.6263 | 0.7502 |
| **XGBoost (tuned)** | **0.8546** | **0.8128** | 0.5144 | 0.6301 | 0.7466 |

Best hyperparameters found by randomised search: `max_depth=3`, `learning_rate=0.03`,
`n_estimators=200`, `subsample=0.8`, `colsample_bytree=0.8`. Cross-validated ROC AUC 0.8644.

Accuracy is reported for comparability only. It is not a selection criterion: predicting no churn
for every customer would score 73.5% while identifying no churner at all.

Top SHAP attributions for the tuned model: dependants, two-year contract, tenure, fibre-optic
internet service, and payment by electronic check.

## Quick start

```bash
pip install -r requirements.txt
python churn_prediction_pipeline.py     # or open the notebook
```

One run reproduces every figure and results file. The notebook
`churn_prediction_pipeline.ipynb` is the same pipeline with commentary and outputs already
rendered, so it can be read on GitHub without executing anything.

## What the pipeline does

1. **Load** the raw dataset. `Total Charges` is stored as text and holds eleven blanks, all at zero tenure — new accounts with no billing history. These are imputed as zero rather than dropped.
2. **Explore** the data across eight views, saved to `charts/`.
3. **Preprocess.** Drop leakage-risk fields (`Churn Score` is IBM's own precomputed propensity, `Churn Reason` is populated only for churned customers, `CLTV` is a downstream metric), drop identifiers and geography, derive four features, one-hot encode with `drop_first=True`. Result: 34 columns, no missing values.
4. **Split** 80:20, stratified, seed 42 — 5,634 training and 1,409 test records, 26.5% churn in both.
5. **Handle imbalance by model family.** SMOTE applied once to the scaled training partition, used only by Logistic Regression; the ensembles weight the loss directly (`class_weight='balanced'`, `scale_pos_weight` = 2.77). Resampling never enters the cross-validation loop.
6. **Train** Logistic Regression, Random Forest and XGBoost, the last both untuned and tuned, which separates the effect of algorithm family from that of configuration.
7. **Tune** XGBoost over 20 sampled combinations, scored by ROC AUC under five-fold stratified cross-validation on training data only.
8. **Evaluate** on the untouched holdout across five metrics.
9. **Explain** the tuned model with SHAP `TreeExplainer`, preferred to gain importance (biased towards high-cardinality features) and to permutation importance (distorted by correlated features).

## Repository layout

```
churn_prediction_pipeline.py      executable pipeline, runs end to end
churn_prediction_pipeline.ipynb   same pipeline, annotated, outputs rendered
IBM_Telco_customer_churn_IBM_dataset.csv
requirements.txt                  pinned environment
charts/                           13 generated figures
results_table.csv                 model comparison
results.json                      metrics and best hyperparameters
shap_importance.csv               global SHAP ranking
*.joblib                          fitted models and the scaler
```

## Reproducibility

`RANDOM_STATE = 42` governs the split, the SMOTE resampling, the randomised search and every model
fit. The environment in `requirements.txt` is the one that produced the figures above; results are
mildly sensitive to library versions, so pin it before comparing numbers.

## Data

IBM Watson Telco Customer Churn dataset, distributed by IBM for unrestricted academic use. The
operator is fictional, based in California, and the records are synthetic and pre-anonymised — no
personally identifiable information is present. Findings do not transfer directly to a UK operator;
see the limitations section of the dissertation.
