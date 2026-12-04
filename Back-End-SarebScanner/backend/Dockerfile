FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ML_PROJECT_PATH=/app/ml \
    STORAGE_DIR=/app/storage

WORKDIR /app

COPY Back-End-SarebScanner/backend/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Kode backend
COPY Back-End-SarebScanner/backend/app ./app

# Kode ML dan model hasil training
COPY Back-End-SarebScanner/backend/ml/src ./ml/src
COPY Back-End-SarebScanner/backend/ml/models ./ml/models

# Folder penyimpanan gambar hasil analisis
RUN mkdir -p /app/storage

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]