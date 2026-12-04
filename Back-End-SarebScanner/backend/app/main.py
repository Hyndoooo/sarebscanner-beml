
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy import inspect, text

from app.database import get_db, Base, engine

from app.models import User, ModelVersion, Batch, Analysis
from app.api.v1.router import api_router


def _init_database_tables(max_attempts: int = 10, delay_seconds: float = 2.0) -> None:
    """Membuat tabel database dengan retry bila PostgreSQL baru saja booting."""
    for attempt in range(1, max_attempts + 1):
        try:
            Base.metadata.create_all(bind=engine)
            print("Tabel database SarebScanner berhasil diperiksa/dibuat.")
            return
        except OperationalError:
            if attempt == max_attempts:
                raise
            time.sleep(delay_seconds)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _init_database_tables()
    yield


app = FastAPI(
    title="SarebScanner API",
    description="Backend API untuk klasifikasi mutu beras",
    version="1.0.0",
    telemetry={"logs": False},
    lifespan=lifespan,
)

default_cors_origins = "http://localhost:3000,http://localhost:5173"
cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", default_cors_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)

app.include_router(api_router)

@app.get("/")
def home():
    return {
        "message": "SarebScanner API berjalan"
    }


@app.get("/db-check")
def database_check(db: Session = Depends(get_db)):

    try:
        result = db.execute(text("SELECT 1")).scalar()

        if result == 1:
            return {
                "status": "success",
                "message": "PostgreSQL berhasil terhubung"
            }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.get("/models-check")
def models_check():

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    required_tables = [
        "users",
        "model_versions",
        "batches",
        "analyses"
    ]

    missing_tables = [
        table for table in required_tables
        if table not in tables
    ]

    return {
        "status": "success" if not missing_tables else "error",
        "tables_found": [
            table for table in required_tables
            if table in tables
        ],
        "missing_tables": missing_tables,
        "total_tables": len(required_tables) - len(missing_tables)
    }