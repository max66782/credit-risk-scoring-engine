
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    RevolvingUtilizationOfUnsecuredLines: float = Field(ge=0)
    age: int = Field(ge=18, le=120)

    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        ge=0,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
    )

    DebtRatio: float = Field(ge=0)
    MonthlyIncome: float | None = Field(default=None, ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(ge=0)
    NumberOfTimes90DaysLate: int = Field(ge=0)
    NumberRealEstateLoansOrLines: int = Field(ge=0)

    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        ge=0,
        alias="NumberOfTime60-89DaysPastDueNotWorse",
    )

    NumberOfDependents: float | None = Field(default=None, ge=0)


class PredictionResponse(BaseModel):
    default_probability: float
    prediction: int
    risk_label: str
    threshold: float
