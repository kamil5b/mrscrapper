from enum import Enum
from typing import List, Optional

from pydantic import BaseModel


class DataType(str, Enum):
    train = "train"
    test = "test"


class ValOptions(BaseModel):
    valDays: int
    preventColdStart: bool


class UploadResponse(BaseModel):
    id: str


class DataProcessingRequest(BaseModel):
    csvId: str
    dataType: DataType
    valOptions: Optional[ValOptions] = None


class ProcessedDataset(BaseModel):
    dataType: str  # "train", "test", or "validation"
    id: str


class DataProcessingResponse(BaseModel):
    message: str
    data: List[ProcessedDataset]


class TrainRequest(BaseModel):
    csvId: str  # train dataset id (from /data-processing output)
    models: List[str]
    seed: Optional[int] = None
    parallelTraining: bool = False


class EvaluationResult(BaseModel):
    modelName: str
    rmsle: float
    mape: float
    smape: float
    mdape: float
    mae: float
    rmse: float


class TrainResponse(BaseModel):
    message: str
    evaluations: Optional[List[EvaluationResult]] = None


class TestCsvRequest(BaseModel):
    csvId: str  # test dataset id (from /data-processing output)
    models: List[str]
    withEvaluation: bool


class ModelPrediction(BaseModel):
    modelName: str
    result: List[float]


class TestCsvResponse(BaseModel):
    y_preds: List[ModelPrediction]
    evaluations: Optional[List[EvaluationResult]] = None
