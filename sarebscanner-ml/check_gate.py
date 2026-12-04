"""
Menguji penolakan "bukan beras" pada satu folder gambar.

    python check_gate.py "C:\\path\\ke\\folder\\foto_bukan_beras"
    python check_gate.py "dataset\\raw\\umum\\bagus" --limit 30

Cara membaca hasil:
- Foto beras seharusnya ditolak sangat jarang (kolom DITOLAK = tidak).
- Foto bukan beras (orang, meja, dll.) seharusnya ditolak (DITOLAK = ya).
- Kalau banyak foto beras ikut ditolak, naikkan "margin" di models/model_meta_v2.json
  (bagian ood). Kalau foto bukan beras lolos, turunkan margin. Tidak perlu melatih ulang.
"""
import argparse
from pathlib import Path

from src.predict import predict_image

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in EXT)[: args.limit]
    if not files:
        print("Tidak ada gambar ditemukan.")
        return

    rejected = 0
    print(f"{'BERKAS':45} {'JARAK':>8} {'AMBANG':>8}  DITOLAK  MUTU")
    for p in files:
        try:
            r = predict_image(p)
        except Exception as e:  # gambar rusak dsb.
            print(f"{p.name[:45]:45} galat: {e}")
            continue
        rej = not r["is_rice"]
        rejected += int(rej)
        print(f"{p.name[:45]:45} {r['nearest_distance']:8.3f} {r['distance_threshold']:8.3f}  "
              f"{'ya' if rej else 'tidak':7}  {r['quality'] or '-'}")

    print(f"\nDitolak: {rejected}/{len(files)}")


if __name__ == "__main__":
    main()
