from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.services.prediction import load_prediction_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_prediction_model()
    yield


app = FastAPI(
    title="Credit Risk Scoring & Explainability Engine",
    description="Credit default risk prediction API with business-oriented thresholding.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "credit-risk-engine",
    }


app.include_router(router)