
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Membaca konfigurasi .env (baik dari CWD maupun folder backend/)
load_dotenv()
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Mengambil konfigurasi PostgreSQL
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "sarebscanner")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

# Membuat URL koneksi PostgreSQL
DATABASE_URL = os.getenv("DATABASE_URL") or (
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Membuat koneksi database
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False
)

# Membuat session database
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base untuk model database
Base = declarative_base()


# Dependency untuk FastAPI
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
