from fastapi import APIRouter, Request

from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.prediction import predict_credit_risk

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict borrower credit risk",
)
def predict(request: Request, borrower: PredictionRequest):
    model = request.app.state.model

    result = predict_credit_risk(
        borrower_data=borrower,
        model=model,
    )

    return result