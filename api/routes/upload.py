import io
import uuid

import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile

from api.db import save_csv
from api.schemas import UploadResponse

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_csv(file: UploadFile):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse CSV: {exc}")

    file_id = str(uuid.uuid4())
    save_csv(file_id, df)

    return UploadResponse(id=file_id)
