# SarebScanner Backend

Backend FastAPI untuk autentikasi Firebase dan koneksi PostgreSQL aplikasi
SarebScanner.

## Persyaratan

- Python 3.11 atau lebih baru
- PostgreSQL
- Firebase project dan service account lokal

## Konfigurasi lokal

1. Buat virtual environment dan instal dependency:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Salin konfigurasi contoh:

   ```powershell
   Copy-Item backend\.env.example backend\.env
   ```

3. Isi nilai database pada `backend/.env`.
4. Letakkan Firebase service account pada
   `backend/credentials/firebase-service-account.json`.
   File ini tidak boleh dikomit atau dibagikan.

## Menjalankan server

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

- API: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Autentikasi frontend

Kirim Firebase ID Token pada setiap endpoint terproteksi:

```http
Authorization: Bearer <firebase_id_token>
```

Endpoint yang tersedia saat ini:

| Method | Path | Deskripsi |
|---|---|---|
| GET | `/` | Status API |
| GET | `/db-check` | Pemeriksaan koneksi PostgreSQL |
| GET | `/models-check` | Pemeriksaan tabel database |
| GET | `/api/v1/auth/me` | Identitas pengguna Firebase |

Untuk frontend web, tambahkan asal development/production ke
`CORS_ORIGINS`, dipisahkan dengan koma.

## Pengujian

Jalankan dari root proyek:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Docker

```powershell
docker compose up --build
```
