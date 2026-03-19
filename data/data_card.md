# Data Card — Credit Card Fraud Detection

## Dataset Identity

| Field | Value |
|---|---|
| Name | Credit Card Fraud Detection |
| Source | [Kaggle / MLG-ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Creators | Machine Learning Group, Université Libre de Bruxelles |
| License | Open Database License (ODbL) |

## Dataset Composition

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraud (Class=1) | 492 (0.173%) |
| Legitimate (Class=0) | 284,315 (99.827%) |
| Time span | 48 hours |
| Features | 31 columns |
| Null values | 0 |
| Duplicate rows | 1,081 (0.38%) |

## Feature Descriptions

| Feature | Description |
|---|---|
| `Time` | Seconds since first transaction. **Dropped** — \|corr\| = 0.012 with Class. |
| `V1`–`V28` | PCA components (anonymised). Mean ≈ 0, std ≈ 1. Actual ranges ±114. |
| `Amount` | Transaction EUR amount. Range [0, 25,691]. Median = $22. **RobustScaled.** |
| `Class` | Target: 0 = legitimate, 1 = fraud. Renamed to `label` in pipeline. |

## Key Fraud Patterns (from EDA)

- **V14:** Strongly **negative** for fraud — top SHAP feature (2.41)
- **V4:** Strongly **positive** for fraud — second SHAP feature (1.69)
- **V12, V10:** Negative for fraud
- **Amount:** Fraud peaks in $500–$1k bucket but overall distribution overlaps heavily
- **Time:** Fraud spikes at hours 0–3 and 27–28 but correlation too weak to use

## Preprocessing Steps

1. Drop 1,081 duplicates (prevents train/test leakage)
2. Drop `Time` column
3. RobustScale `Amount`
4. Stratified 70/15/15 split — fraud rate preserved at 0.1727% in each split
5. Save training features as baseline CSV for PSI drift monitoring

## Limitations

- V1–V28 are anonymised — domain interpretation not possible
- 2-day window — seasonal/evolving fraud patterns not captured
- European cardholders only — geographic generalisation untested
- Static model — drift monitoring triggers retraining when distributions shift

## Citation

```
Dal Pozzolo et al. "Calibrating Probability with Undersampling for Unbalanced
Classification." IEEE SSCI 2015.
```
