# Breast Cancer Classification & Explainable AI

An academic machine learning project exploring breast tumor classification, patient stratification, and interpretable prediction using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

The project follows the **CRISP-DM methodology**, with a particular focus on reducing false negatives in malignant tumor classification while preserving interpretability and predictive performance.

## Project Highlights

- Comparative evaluation of classical machine learning and deep learning models.
- Cost-sensitive learning, hyperparameter optimization, and decision threshold tuning.
- Patient stratification using Principal Component Analysis (PCA) and Gaussian Mixture Models (GMM).
- Explainable AI using Elastic Net stability selection and global/local SHAP explanations.
- Feature reduction from 30 original measurements to a five-feature panel, achieving a recorded ROC-AUC of **0.9966** and accuracy of **97.66%** on the notebook's test split.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset contains 569 observations and 30 numerical features derived from digitized fine needle aspirate (FNA) images of breast masses.

| Class | Samples | Proportion |
| --- | ---: | ---: |
| Benign | 357 | 62.7% |
| Malignant | 212 | 37.3% |
| Total | 569 | 100% |

Features describe cell nucleus morphology, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. Each characteristic is represented by mean, standard error, and worst measurements.

## Methodology

The workflow is organized around three business objectives (BOs):

| Objective | Approach |
| --- | --- |
| BO1 — Tumor classification | Supervised learning, cross-validation, class weighting, hyperparameter search, threshold optimization |
| BO2 — Patient stratification | PCA, Gaussian mixture clustering, cluster stability and error analysis |
| BO3 — Robustness and interpretability | Elastic Net, stability selection, SHAP, compact feature panels |

Data preparation includes exploratory analysis, correlation-based feature reduction, model-specific scaling, skewness correction, and stratified train/test splitting.

## 1. Supervised Learning

The experiments cover linear regression as a classification baseline, logistic/softmax regression, k-nearest neighbors, linear SVM, multilayer perceptron (MLP), hybrid GRU–SVM, XGBoost, and TabNet.

Model evaluation emphasizes sensitivity (malignant recall), specificity (benign recall), F1-score, ROC-AUC, and false-negative counts in addition to accuracy.

### Selected experimental results

The following results are taken from the notebook's recorded out-of-fold (OOF) model comparison after model and/or threshold optimization.

| Model | Accuracy | Sensitivity | Specificity | F1 (malignant) | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Softmax (tuned threshold) | **98.07%** | 96.23% | **99.16%** | **0.9737** | 8 |
| MLP (tuned threshold) | 97.36% | 97.17% | 97.48% | 0.9649 | 6 |
| Linear SVM (tuned threshold) | 96.13% | 97.64% | 95.24% | 0.9495 | 5 |
| XGBoost | 92.27% | **98.11%** | 88.80% | 0.9043 | **4** |
| TabNet | 95.78% | 95.75% | 95.80% | 0.9442 | 9 |

XGBoost achieved the highest malignant recall in this comparison, while softmax regression provided the highest overall accuracy and specificity. These results illustrate the trade-off between missed malignant cases and false-positive predictions.

## 2. Unsupervised Learning & Patient Stratification

PCA was used to explore the underlying structure of the data. The first seven principal components accounted for approximately **90.09%** of the variance in the analyzed feature representation.

Gaussian Mixture Models were used to identify three groups in the training data:

| Cluster | Benign | Malignant | Observed profile |
| --- | ---: | ---: | --- |
| 0 | 30 | 121 | Predominantly malignant |
| 1 | 199 | 6 | Predominantly benign |
| 2 | 21 | 21 | Mixed / ambiguous |

The cluster analysis was subsequently used to investigate where classification errors occur. In the predominantly malignant test cluster, lowering the global classifier's decision threshold from 0.50 to 0.35 reduced recorded false negatives from three to one, increasing malignant recall from 94.12% to 98.04%, with no observed increase in false positives within that cluster.

## 3. Explainable AI & Feature Reduction

A compact logistic regression model was developed through Elastic Net stability selection, SHAP-based feature ranking, and redundancy reduction.

The final panel contains five morphological features:

- `radius_worst`
- `texture_worst`
- `smoothness_worst`
- `radius_se`
- `symmetry_worst`

### Compact model performance

| Metric | Baseline logistic regression | Five-feature model |
| --- | ---: | ---: |
| ROC-AUC | 0.9975 | 0.9966 |
| Accuracy | 97.08% | 97.66% |
| Sensitivity | 93.75% | 93.75% |
| Specificity | 99.07% | 100.00% |

The five-feature model reduces the number of input measurements by approximately **83%**, while retaining a similar ROC-AUC in the recorded test-split evaluation. Global SHAP rankings and local waterfall plots illustrate feature contributions to individual predictions.

The notebook also includes a demonstration of prediction on standardized inputs and export of the trained model, ordered feature list, and SHAP explainer using Joblib and JSON.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Language & environment | Python, Jupyter Notebook |
| Data processing | NumPy, pandas, SciPy, statsmodels |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | TensorFlow/Keras, PyTorch TabNet |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib, JSON |

## Exploring the Project

Open [`crispdm_breast.ipynb`](crispdm_breast.ipynb) in GitHub or Jupyter to explore the workflow, visualizations, and recorded experimental results. The notebook expects a local WDBC dataset named `data.csv`.

The deployment section of the notebook also describes a FastAPI REST API, Flask interface, Docker/Makefile automation, and MLflow experiment tracking. These components are documented as part of the project workflow; their implementation and execution are not verified by this README.

## Limitations

This repository documents an academic group project and its recorded experiments. The results have not been independently reproduced, and threshold-optimized results should be treated as exploratory rather than independent external validation. The project is intended for educational and research purposes, not clinical diagnosis or medical decision-making.

## Future Work

- Validate the preprocessing and inference pipeline end to end.
- Evaluate generalization on independent datasets.
- Further investigate model calibration and robustness.
- Extend the analysis to multimodal data and additional explainability methods.
