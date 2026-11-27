
import os

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.database import get_db, Base, engine

from app.models import User, ModelVersion, Batch, Analysis
from app.api.v1.router import api_router

app = FastAPI(
    title="SarebScanner API",
    description="Backend API untuk klasifikasi mutu beras",
    version="1.0.0"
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
    allow_credentials=bool(cors_origins),
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)

app.include_router(api_router)

@app.on_event("startup")
def create_database_tables():
    Base.metadata.create_all(bind=engine)
    print("Tabel database SarebScanner berhasil diperiksa/dibuat.")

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

from sqlalchemy import inspect
from app.database import engine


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