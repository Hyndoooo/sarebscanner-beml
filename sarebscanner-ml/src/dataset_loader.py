
from pathlib import Path
import json
import re

import cv2
import pandas as pd


# ==========================================
# KONFIGURASI KELAS
# ==========================================

CLASS_NAMES = {
    0: "Bagus",
    1: "Sedang",
    2: "Kurang Baik",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ==========================================
# NORMALISASI NAMA FOLDER
# ==========================================

def normalize_name(name):
    name = name.lower()
    name = name.replace("_", " ")
    name = name.replace("-", " ")
    name = re.sub(r"\s+", " ", name)

    return name.strip()


# ==========================================
# DETEKSI LABEL
# ==========================================

def detect_label(image_path):
    path = Path(image_path)

    for parent in path.parents:
        folder = normalize_name(parent.name)

        if folder in ["kurang baik", "buruk"]:
            return 2

        if folder == "sedang":
            return 1

        if folder == "bagus":
            return 0

    return None


# ==========================================
# DETEKSI VARIETAS
# ==========================================

def detect_variety(image_path):
    path_text = normalize_name(str(image_path))

    if "inpari" in path_text:
        return "Inpari"

    if "ciliwung" in path_text:
        return "Ciliwung"

    if "ciherang" in path_text or "ir64" in path_text:
        return "Ciherang IR64"

    if "umum" in path_text:
        return "Umum"

    return "Tidak Diketahui"


# ==========================================
# DETEKSI JARAK
# ==========================================

def detect_distance(image_path):
    path_text = normalize_name(str(image_path))

    if "dekat" in path_text:
        return "Dekat"

    if "jauh" in path_text:
        return "Jauh"

    return "Tidak Diketahui"


# ==========================================
# DETEKSI SUMBER
# ==========================================

def detect_source(image_path):
    path_text = normalize_name(str(image_path))

    if "inpari" in path_text:
        return "Inpari"

    if "ciliwung" in path_text:
        return "Ciliwung"

    if "ciherang" in path_text or "ir64" in path_text:
        return "Ciherang IR64"

    if "umum" in path_text:
        return "Umum"

    if "jarak" in path_text:
        return "Jarak"

    return "Lainnya"


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset(dataset_root, check_image=True):

    dataset_root = Path(dataset_root)

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_root.resolve()}"
        )

    image_files = [
        path
        for path in dataset_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nTotal gambar ditemukan: {len(image_files)}")

    records = []
    invalid_images = []
    unknown_labels = []

    for image_path in image_files:

        label_id = detect_label(image_path)

        if label_id is None:
            unknown_labels.append(str(image_path))
            continue

        if check_image:
            image = cv2.imread(str(image_path))

            if image is None:
                invalid_images.append(str(image_path))
                continue

        records.append({
            "image_path": str(image_path.resolve()),
            "label": CLASS_NAMES[label_id],
            "label_id": label_id,
            "variety": detect_variety(image_path),
            "distance": detect_distance(image_path),
            "source": detect_source(image_path),
        })

    df = pd.DataFrame(records)

    if not df.empty:
        df = df.drop_duplicates(subset=["image_path"])
        df = df.reset_index(drop=True)

    print("\n========== HASIL DATASET ==========")
    print(f"Gambar valid        : {len(df)}")
    print(f"Gambar rusak        : {len(invalid_images)}")
    print(f"Label tidak dikenal : {len(unknown_labels)}")

    if not df.empty:
        print("\nDistribusi kelas:")
        print(df["label"].value_counts())

        print("\nDistribusi varietas:")
        print(df["variety"].value_counts())

        print("\nDistribusi jarak:")
        print(df["distance"].value_counts())

    return df, invalid_images, unknown_labels


# ==========================================
# SIMPAN INDEX DATASET
# ==========================================

def save_dataset_index(
    df,
    output_path="outputs/dataset/dataset_index.csv"
):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print(f"\nDataset index disimpan: {output_path}")


# ==========================================
# SIMPAN LAPORAN DATASET
# ==========================================

def save_dataset_report(
    df,
    invalid_images,
    unknown_labels,
    output_path="outputs/dataset/dataset_report.json"
):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "total_images": int(len(df)),
        "invalid_images": len(invalid_images),
        "unknown_labels": len(unknown_labels),
        "class_distribution": {},
        "variety_distribution": {},
        "distance_distribution": {},
        "invalid_image_paths": invalid_images,
        "unknown_label_paths": unknown_labels,
    }

    if not df.empty:
        report["class_distribution"] = {
            str(key): int(value)
            for key, value in df["label"].value_counts().items()
        }

        report["variety_distribution"] = {
            str(key): int(value)
            for key, value in df["variety"].value_counts().items()
        }

        report["distance_distribution"] = {
            str(key): int(value)
            for key, value in df["distance"].value_counts().items()
        }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Laporan dataset disimpan: {output_path}")
