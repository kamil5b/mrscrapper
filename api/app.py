from fastapi import FastAPI

from api.db import init_db
from api.routes.data_processing import router as data_processing_router
from api.routes.test_csv import router as test_csv_router
from api.routes.train import router as train_router
from api.routes.upload import router as upload_router

app = FastAPI(
    title="Price Anomaly API",
    description="API for price anomaly detection — upload CSVs, process data, train models, and run inference.",
    version="1.0.0",
)


@app.on_event("startup")
def startup():
    init_db()


app.include_router(upload_router)
app.include_router(data_processing_router)
app.include_router(train_router)
app.include_router(test_csv_router)


@app.get("/health")
def health():
    return {"status": "ok"}
