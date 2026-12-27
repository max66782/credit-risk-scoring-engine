# Credit Risk Scoring & Explainability Engine

An end-to-end machine learning project that predicts borrower default risk using XGBoost, optimizes classification thresholds using business-loss assumptions, and explains predictions using SHAP.

The project includes a modular ML pipeline, a FastAPI prediction service, Pydantic validation, automated tests, and Docker deployment.

## 1. Business Problem

Financial institutions need to identify borrowers who are more likely to default on their credit obligations.

However, a default-risk model should not be evaluated using accuracy alone. False negatives (missed risky borrowers) and false positives (safe borrowers incorrectly flagged as risky) have different business implications.

This project explores how machine learning, business-oriented threshold selection, and model explainability can support credit-risk assessment.

## 2. Project Objectives

- Build a credit default prediction model using XGBoost.
- Handle missing values and imbalanced target classes.
- Evaluate performance using ROC-AUC, PR-AUC, precision, recall, and F1-score.
- Optimize the classification threshold using an assumed business-loss function.
- Explain global and individual predictions using SHAP.
- Serve predictions through a FastAPI application.
- Validate API inputs using Pydantic.
- Containerize the application using Docker.

## 3. Tech Stack

| Category | Technologies |
|---|---|
| Language | Python 3.11 |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| API | FastAPI, Pydantic |
| Testing | Pytest |
| Deployment | Docker |
| Experimentation | Jupyter Notebook |
| Version Control | Git, GitHub |

## 4. Dataset

**Give Me Some Credit — Kaggle**

Source: https://www.kaggle.com/competitions/GiveMeSomeCredit/data

- 150,000 observations
- 10 input features
- 1 binary target variable
- Positive class: 6.68%
- Negative class: 93.32%

Target variable: `SeriousDlqin2yrs`

The dataset contains borrower information such as age, income, debt ratio, credit utilization, and historical delinquency.

**Data quality considerations:**
- Monthly income has approximately 19.82% missing values.
- Number of dependents has approximately 2.62% missing values.
- 609 duplicate rows were identified.
- Several features contain extreme values and skewed distributions.
- The target variable is imbalanced.

Missing numerical values are handled using median imputation with missing-value indicators.

## 5. Model Development

XGBoost was selected as the primary classification algorithm.

A Scikit-learn Pipeline combines preprocessing and model inference to ensure consistent transformations during training and prediction.

Two model configurations were evaluated:

1. Baseline XGBoost.
2. Class-weighted XGBoost using `scale_pos_weight`.

The baseline model was retained as the primary candidate based on its out-of-fold business-loss comparison.

## 6. Business-Loss Threshold Optimization

A default classification threshold of 0.5 is not necessarily optimal for credit-risk applications.

This project uses an illustrative cost function:

`Business Loss = (5 × False Negatives) + (1 × False Positives)`

The 5:1 ratio is an assumed relative cost, not an estimate of actual bank losses.

Threshold selection was performed using out-of-fold training predictions, keeping the test set separate from threshold selection.

**Baseline model results:**

| Metric | Threshold 0.50 | Threshold 0.16 |
|---|---:|---:|
| Precision | 0.5985 | 0.3640 |
| Recall | 0.1940 | 0.5666 |
| F1-score | 0.2930 | 0.4432 |
| Business Loss | 8,341 | 6,330 |

The lower threshold improves recall and reduces the simulated business loss on the held-out test set, at the expense of precision.

These results illustrate why classification thresholds should reflect business objectives rather than defaulting to 0.5.

## 7. Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was used to interpret model predictions.

The analysis includes:

- Global feature importance.
- SHAP summary and beeswarm analysis.
- Individual borrower-level explanations.
- Feature contributions to predicted risk.

The model's most influential features included revolving credit utilization, delinquency history, and borrower age.

SHAP values describe model attribution, not causal relationships.

## 8. Project Architecture

```text
credit-risk-engine/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   ├── schemas/
│   │   └── prediction.py
│   ├── services/
│   │   └── prediction.py
│   └── main.py
│
├── src/
│   ├── data/
│   ├── features/
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── persistence.py
│   └── explainability/
│       └── shap_explainer.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## 9. API Usage

The application exposes a REST API using FastAPI.

**Health Check**

`GET /health`

**Prediction Endpoint**

`POST /predict`

Example request:

```json
{
  "RevolvingUtilizationOfUnsecuredLines": 0.5,
  "age": 35,
  "NumberOfTime30-59DaysPastDueNotWorse": 1,
  "DebtRatio": 0.4,
  "MonthlyIncome": 50000,
  "NumberOfOpenCreditLinesAndLoans": 5,
  "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 1,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfDependents": 2
}
```

Example response:

```json
{
  "default_probability": 0.0860,
  "prediction": 0,
  "risk_label": "Low Risk",
  "threshold": 0.16
}
```

Interactive API documentation:

`http://localhost:8000/docs`

## 10. Running the Project

### Environment Setup

```bash
git clone https://github.com/max66782/credit-risk-scoring-engine.git

cd credit-risk-scoring-engine

python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

### Dataset Setup

Download `cs-training.csv` from the [Kaggle Give Me Some Credit competition](https://www.kaggle.com/competitions/GiveMeSomeCredit/data).

Place the file inside:

`data/raw/cs-training.csv`

The raw dataset and trained model artifacts are excluded from Git.

### Train the Model

Activate your virtual environment and run:

```bash
python -m src.models.run_training
```

This command:
- Loads the raw dataset.
- Creates a stratified 80:20 train-test split.
- Trains the baseline XGBoost pipeline on 120,000 samples.
- Saves the trained pipeline to `models/credit_risk_model.joblib`.

### Run API

After successful model training:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

`http://localhost:8000/docs`

### Run Tests

```bash
pytest -v
```

### Docker Deployment

After generating the trained model artifact:

```bash
docker build -t credit-risk-engine:v1 .

docker run -d \
  --name credit-risk-api \
  -p 8000:8000 \
  credit-risk-engine:v1
```

## 11. Testing and Validation

The API includes automated tests for:

- Successful predictions.
- Invalid input types.
- Unexpected request fields.
- Missing required fields.
- Negative age validation.
- Negative debt-ratio validation.
- Optional missing borrower fields.

**Current test result: 7 passed.**

Docker deployment was also verified through the health-check and prediction endpoints.

## 12. Limitations and Responsible Use

- The dataset represents a US credit-risk context and is not validated for Indian lending conditions.
- The business-loss ratio is illustrative and should be calibrated using actual institutional costs.
- Model performance on historical data does not guarantee future performance.
- SHAP explanations do not establish causality.
- The system is a portfolio demonstration, not a production-approved credit underwriting system.
- Predictions should not be used as the sole basis for real lending decisions.

## 13. Future Improvements

- Model monitoring and data drift detection.
- More robust model validation.
- Decision threshold calibration using real business costs.
- Model versioning and reproducibility improvements.
- Additional API monitoring and operational logging.

---

**Built as a practical FinTech machine learning engineering portfolio project.**