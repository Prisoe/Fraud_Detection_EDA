# Fraud Detection — ML Research Repo

End-to-end credit card fraud detection project. This repo documents the full ML
lifecycle: data analysis, preprocessing, feature engineering, modelling, and
explainability. **Deployment is handled by a separate MLOps pipeline** that
provisions the infrastructure and serves predictions via a live SageMaker endpoint.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      This Repository                           │
│                                                                 │
│  data/          →  Dataset card + sample                       │
│  notebooks/     →  EDA, preprocessing, modelling, SHAP         │
│  src/           →  Reusable Python modules                      │
│  models/        →  Saved model artifacts + threshold            │
│  reports/       →  Evaluation report (Markdown)                 │
└──────────────────────────────┬──────────────────────────────────┘
                               │ trained model artifacts
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              MLOps Pipeline (fraud-mlops repo)                  │
│                                                                 │
│  SageMaker Pipelines  →  Validate → Preprocess → Train →       │
│  Evaluate → Quality Gate → Model Registry → Endpoint           │
│                                                                 │
│  Endpoint: fraud-detection-endpoint (us-east-1)                │
│  Input:  {"instances": [[V1..V28, Amount]]}  (29 features)     │
│  Output: {"predictions": [0|1], "probabilities": [float], ...} │
└─────────────────────────────────────────────────────────────────┘
```

---

## Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(MLG-ULB, Université Libre de Bruxelles)

| Property | Value |
|---|---|
| Rows | 284,807 transactions |
| Fraud | 492 (0.173%) |
| Features | V1–V28 (PCA), Time, Amount, Class |
| Time span | 2 days |
| Nulls | 0 |
| Duplicates | 1,081 (0.38%) |

> **Note:** `creditcard.csv` is not committed to this repo (150MB). Download
> from Kaggle and place at `data/raw/creditcard.csv`.

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection-mlops
cd fraud-detection-mlops

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run notebooks in order
jupyter lab
```

Or open directly in Colab — each notebook has a Colab badge at the top.

---

## Notebooks

| # | Notebook | Description |
|---|---|---|
| 01 | `notebooks/01_eda.ipynb` | Class imbalance, Time/Amount analysis, V feature distributions |
| 02 | `notebooks/02_preprocessing.ipynb` | Deduplication, RobustScaler, stratified splits, baseline CSV |
| 03 | `notebooks/03_modelling.ipynb` | Baseline vs XGBoost, scale_pos_weight, AUPRC comparison |
| 04 | `notebooks/04_threshold.ipynb` | PR curve, cost-function threshold optimisation |
| 05 | `notebooks/05_shap.ipynb` | SHAP beeswarm, feature importance, single-prediction explanation |
| 06 | `notebooks/06_inference.ipynb` | Invoking the live SageMaker endpoint |

---

## Key Modelling Decisions

### Why XGBoost over Random Forest?

| | Random Forest | XGBoost |
|---|---|---|
| Imbalance handling | `class_weight='balanced'` | Native `scale_pos_weight` |
| Speed (284k rows) | Slower | `tree_method='hist'` is fast |
| Primary metric | macro F1 | AUPRC |
| Test AUPRC | 0.848 | **0.865** |

### Why AUPRC not Accuracy or ROC-AUC?

With 0.173% fraud, a model predicting "all legitimate" achieves 99.83% accuracy.
AUPRC measures the precision-recall tradeoff *only for the fraud class* across all
thresholds. A random baseline AUPRC ≈ 0.002. Scoring 0.865 means the model
genuinely distinguishes fraud from legitimate transactions.

### Why RobustScaler on Amount?

Amount has extreme outliers (max = $25,691 vs median = $22). RobustScaler uses
the IQR instead of mean/std, making it resistant to these outliers. StandardScaler
would compress the useful signal from typical transactions.

### Imbalance Handling

`scale_pos_weight = 577.9` (ratio of legitimate to fraud in training data).
This tells XGBoost to penalise missing a fraud transaction ~578× more than a
false alarm — appropriate given the class ratio.

### Threshold Optimisation

The default threshold of 0.5 is wrong for imbalanced fraud detection. We sweep
the full precision-recall curve and select the threshold that minimises:

```
cost = FN_cost × FN + FP_cost × FP
```

With `FN_cost=10, FP_cost=1` (missing fraud is 10× costlier than a false alarm),
the optimal threshold is **0.0615** — much lower than 0.5, reflecting the
business reality that catching fraud matters more than avoiding false alarms.

---

## Model Performance

Evaluated on held-out test set (15% stratified split, 42,722 rows):

| Metric | Value |
|---|---|
| AUPRC (primary) | 0.865 |
| ROC-AUC | 0.971 |
| F1 @ optimal threshold | ~0.82 |
| Threshold | 0.0615 |
| 5-fold CV AUPRC | 0.863 ± 0.008 |

Full evaluation: [`reports/evaluation.md`](reports/evaluation.md)

---

## SHAP Feature Importance

Top features by mean |SHAP| (from EDA notebook):

| Rank | Feature | Mean |SHAP| | Direction |
|---|---|---|---|
| 1 | V14 | 2.41 | Negative → fraud |
| 2 | V4  | 1.69 | Positive → fraud |
| 3 | V12 | 0.77 | Negative → fraud |
| 4 | V10 | 0.61 | Negative → fraud |
| 5 | V11 | 0.45 | Positive → fraud |

> Note: correlation analysis ranked V17 #1, but SHAP (which captures nonlinear
> contributions) ranked V14 #1. SHAP is the more reliable signal for XGBoost.

---

## Inference API

Predictions are served via a live **SageMaker real-time endpoint**.
See `notebooks/06_inference.ipynb` for full examples.

**Quick invoke (AWS CLI):**
```bash
echo '{"instances": [[-1.36, -0.07, 2.54, 1.38, -0.34, 0.46, 0.24, 0.10,
  0.36, 0.09, -0.55, -0.62, -0.99, -0.31, 1.47, -0.47, 0.21, 0.03,
  0.40, 0.25, -0.02, 0.28, -0.11, 0.07, 0.13, -0.19, 0.13, -0.02, 149.62]]}' \
  > payload.json

aws sagemaker-runtime invoke-endpoint \
  --endpoint-name fraud-detection-endpoint \
  --content-type application/json \
  --body fileb://payload.json \
  out.json --region us-east-1

cat out.json
```

**Response shape:**
```json
{
  "predictions":   [0],
  "probabilities": [0.021],
  "threshold":     0.0615,
  "n_flagged":     0
}
```

**Input format:** 29 features — V1 through V28 (PCA-anonymised), then Amount
(RobustScaler-transformed). `Time` is dropped before sending.

---

## Repo Structure

```
fraud-detection-mlops/
├── data/
│   ├── data_card.md              # Dataset documentation
│   └── raw/                      # Place creditcard.csv here (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modelling.ipynb
│   ├── 04_threshold.ipynb
│   ├── 05_shap.ipynb
│   └── 06_inference.ipynb
├── src/
│   ├── preprocess.py             # Reusable preprocessing module
│   ├── train.py                  # Model training
│   ├── evaluate.py               # Evaluation utilities
│   ├── explain.py                # SHAP utilities
│   └── invoke_endpoint.py        # SageMaker endpoint client
├── models/
│   ├── model.joblib              # Trained XGBoost model
│   ├── threshold.json            # Optimal threshold + metadata
│   └── shap_summary.json         # SHAP feature importance
├── reports/
│   └── evaluation.md             # Full model evaluation report
├── docs/
│   └── architecture.png          # Architecture diagram
├── requirements.txt
├── .gitignore
└── README.md
```

---

## MLOps Pipeline

Training, evaluation, and deployment are automated via the companion repo:
**[fraud-mlops](https://github.com/YOUR_USERNAME/fraud-mlops)**

The pipeline runs on AWS SageMaker and covers:
- Data validation (schema, fraud rate, null checks)
- Preprocessing + stratified splitting
- XGBoost training with cross-validation
- AUPRC quality gate (≥ 0.80 to register)
- Champion/challenger model comparison
- Real-time endpoint with DataCapture
- PSI drift monitoring + CloudWatch alarms
- Auto-retraining trigger on drift breach

---

## References

- Dataset: Andrea Dal Pozzolo et al., "Calibrating Probability with Undersampling
  for Unbalanced Classification," IEEE SSCI 2015
- SHAP: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 2017
- PSI: "Population Stability Index as a measure of model drift," industry standard
