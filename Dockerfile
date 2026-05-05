FROM python:3.12-slim

# System deps needed by catboost / lightgbm / xgboost native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY main_api.py .

EXPOSE 8000

VOLUME ["/app/data"]

CMD ["python", "main_api.py"]
