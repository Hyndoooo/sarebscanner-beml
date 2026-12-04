# Kontrak API Firebase Authentication

Base URL lokal: `http://127.0.0.1:8000`

## Mendapatkan identitas pengguna saat ini

- **Nama:** Current user
- **Method:** `GET`
- **URL:** `/api/v1/auth/me`
- **Tujuan:** Memverifikasi Firebase ID Token dan mengembalikan identitas yang berasal dari token.
- **Autentikasi:** Wajib.
- **Header:** `Authorization: Bearer <firebase_id_token>`
- **Request body:** Tidak ada.

Contoh:

```http
GET /api/v1/auth/me HTTP/1.1
Host: 127.0.0.1:8000
Authorization: Bearer <firebase_id_token>
```

Response `200`:

```json
{
  "uid": "firebase-user-uid",
  "email": "user@example.com",
  "full_name": "Nama Pengguna",
  "photo_url": "https://example.com/photo.jpg",
  "email_verified": true
}
```

`email`, `full_name`, dan `photo_url` dapat bernilai `null` bila claim tersebut
tidak tersedia pada token. `uid` selalu berasal dari token yang telah diverifikasi;
endpoint tidak menerima UID dari request.

Error:

- `401 Unauthorized`: Bearer token tidak dikirim, tidak valid, kedaluwarsa,
  dicabut, atau pengguna dinonaktifkan.
- `500 Internal Server Error`: konfigurasi Firebase Admin di backend tidak
  tersedia atau tidak valid. Detail credential tidak dikirim ke client.

Contoh Flutter:

```dart
final idToken = await FirebaseAuth.instance.currentUser!.getIdToken();
final response = await http.get(
  Uri.parse('$baseUrl/api/v1/auth/me'),
  headers: {'Authorization': 'Bearer $idToken'},
);
```

Dokumentasi interaktif tersedia di `/docs`.

## Konfigurasi Firebase Admin lokal

1. Gunakan Firebase project yang sama dengan aplikasi Flutter. Ambil Project ID
   dari Firebase Console.
2. Untuk pengembangan lokal, buat service account key dari
   **Project settings → Service accounts → Generate new private key**.
3. Simpan file tersebut di `backend/credentials/` dan jangan kirim ke Flutter,
   commit ke repository, atau bagikan lewat chat.
4. Tambahkan `FIREBASE_PROJECT_ID` dan
   `GOOGLE_APPLICATION_CREDENTIALS=credentials/firebase-service-account.json`
   ke `backend/.env` yang sudah ada. Jangan mengganti konfigurasi database di
   file tersebut.
5. Jalankan Uvicorn dari folder `backend`. Google Application Default
   Credentials akan membaca service account dari path tersebut.

Di production, utamakan Application Default Credentials dari service identity
platform hosting daripada menyimpan service account JSON.
