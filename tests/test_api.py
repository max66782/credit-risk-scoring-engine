import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


VALID_BORROWER = {
    "RevolvingUtilizationOfUnsecuredLines": 0.5,
    "age": 35,
    "NumberOfTime30-59DaysPastDueNotWorse": 1,
    "DebtRatio": 0.4,
    "MonthlyIncome": 50000,
    "NumberOfOpenCreditLinesAndLoans": 5,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2,
}


def test_valid_prediction(client):
    response = client.post("/predict", json=VALID_BORROWER)

    assert response.status_code == 200
    data = response.json()

    assert 0 <= data["default_probability"] <= 1
    assert data["prediction"] in [0, 1]
    assert data["risk_label"] in ["High Risk", "Low Risk"]
    assert data["threshold"] == 0.16


def test_invalid_input(client):
    borrower = VALID_BORROWER.copy()
    borrower["age"] = "invalid"

    response = client.post("/predict", json=borrower)
    assert response.status_code == 422


def test_unexpected_field(client):
    borrower = VALID_BORROWER.copy()
    borrower["unexpected_field"] = 123

    response = client.post("/predict", json=borrower)
    assert response.status_code == 422


def test_missing_required_field(client):
    borrower = VALID_BORROWER.copy()
    del borrower["age"]

    response = client.post("/predict", json=borrower)
    assert response.status_code == 422


def test_negative_age_rejected(client):
    borrower = VALID_BORROWER.copy()
    borrower["age"] = -5

    response = client.post("/predict", json=borrower)
    assert response.status_code == 422


def test_negative_debt_ratio_rejected(client):
    borrower = VALID_BORROWER.copy()
    borrower["DebtRatio"] = -0.5

    response = client.post("/predict", json=borrower)
    assert response.status_code == 422


def test_optional_fields_can_be_missing(client):
    borrower = VALID_BORROWER.copy()
    borrower.pop("MonthlyIncome")
    borrower.pop("NumberOfDependents")

    response = client.post("/predict", json=borrower)

    assert response.status_code == 200
    assert 0 <= response.json()["default_probability"] <= 1