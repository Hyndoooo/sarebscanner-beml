
from pathlib import Path

import cv2
import numpy as np

try:
    from skimage.feature import graycomatrix, graycoprops
except ImportError:
    from skimage.feature import greycomatrix as graycomatrix
    from skimage.feature import greycoprops as graycoprops


# =========================================================
# KONFIGURASI 51 FITUR
# =========================================================

GLCM_ANGLES = [
    0,
    np.pi / 6,
    np.pi / 3,
    np.pi / 2,
    2 * np.pi / 3,
    5 * np.pi / 6,
]

GLCM_PROPERTIES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
]


def calculate_statistics(values, prefix):
    """Menghasilkan mean dan standar deviasi dari satu channel."""
    values = np.asarray(values, dtype=np.float32)

    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
        }

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
    }


def extract_grayscale_features(gray, mask):
    """
    6 fitur:
    mean, std, median, min, max, entropy.
    """
    pixels = gray[mask > 0]

    if pixels.size == 0:
        pixels = gray.reshape(-1)

    histogram = np.bincount(
        pixels.astype(np.uint8),
        minlength=256
    ).astype(np.float64)

    probabilities = histogram / max(histogram.sum(), 1)

    nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(nonzero * np.log2(nonzero))

    return {
        "gray_mean": float(np.mean(pixels)),
        "gray_std": float(np.std(pixels)),
        "gray_median": float(np.median(pixels)),
        "gray_min": float(np.min(pixels)),
        "gray_max": float(np.max(pixels)),
        "gray_entropy": float(entropy),
    }


def extract_color_features(rgb, mask):
    """
    12 fitur:
    RGB: mean dan std masing-masing channel (6).
    HSV: mean dan std masing-masing channel (6).
    """
    foreground = mask > 0

    if not np.any(foreground):
        foreground = np.ones(mask.shape, dtype=bool)

    rgb_pixels = rgb[foreground]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv_pixels = hsv[foreground]

    features = {}

    for index, channel in enumerate(["r", "g", "b"]):
        features.update(
            calculate_statistics(rgb_pixels[:, index], f"rgb_{channel}")
        )

    for index, channel in enumerate(["h", "s", "v"]):
        features.update(
            calculate_statistics(hsv_pixels[:, index], f"hsv_{channel}")
        )

    return features


def extract_glcm_features(gray, mask):
    """
    24 fitur:
    4 properti GLCM x 6 sudut.
    """
    foreground = mask > 0

    if not np.any(foreground):
        foreground = np.ones(mask.shape, dtype=bool)

    # Cari area objek agar background di luar objek tidak
    # mendominasi perhitungan tekstur.
    ys, xs = np.where(foreground)

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    gray_crop = gray[y_min:y_max, x_min:x_max].copy()
    mask_crop = foreground[y_min:y_max, x_min:x_max]

    # Isi area luar objek dengan median intensitas objek.
    foreground_values = gray_crop[mask_crop]
    fill_value = int(np.median(foreground_values))

    gray_crop[~mask_crop] = fill_value

    # Kuantisasi grayscale menjadi 16 level.
    quantized = (gray_crop // 16).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=GLCM_ANGLES,
        levels=16,
        symmetric=True,
        normed=True,
    )

    features = {}

    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)[0]

        for angle_index, value in enumerate(values):
            features[
                f"glcm_{prop}_angle_{angle_index + 1}"
            ] = float(value)

    return features


def extract_geometry_features(mask):
    """
    8 fitur statistik geometri kontur:
    area mean/std,
    perimeter mean/std,
    aspect ratio mean,
    eccentricity mean,
    solidity mean,
    extent mean.
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    image_area = mask.shape[0] * mask.shape[1]
    min_area = max(5.0, image_area * 0.0001)

    areas = []
    perimeters = []
    aspect_ratios = []
    eccentricities = []
    solidities = []
    extents = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        x, y, width, height = cv2.boundingRect(contour)

        if width == 0 or height == 0:
            continue

        aspect_ratio = max(width, height) / max(
            min(width, height), 1
        )

        # Eccentricity dihitung dari momen kontur.
        moments = cv2.moments(contour)

        if moments["m00"] != 0:
            mu20 = moments["mu20"] / moments["m00"]
            mu02 = moments["mu02"] / moments["m00"]
            mu11 = moments["mu11"] / moments["m00"]

            covariance = np.array([
                [mu20, mu11],
                [mu11, mu02],
            ])

            eigenvalues = np.linalg.eigvalsh(covariance)
            eigenvalues = np.maximum(eigenvalues, 0)

            largest = float(np.max(eigenvalues))
            smallest = float(np.min(eigenvalues))

            eccentricity = (
                np.sqrt(1 - smallest / largest)
                if largest > 0 else 0.0
            )
        else:
            eccentricity = 0.0

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        solidity = area / hull_area if hull_area > 0 else 0.0
        extent = area / (width * height)

        areas.append(area)
        perimeters.append(perimeter)
        aspect_ratios.append(aspect_ratio)
        eccentricities.append(eccentricity)
        solidities.append(solidity)
        extents.append(extent)

    if not areas:
        return {
            "geometry_area_mean": 0.0,
            "geometry_area_std": 0.0,
            "geometry_perimeter_mean": 0.0,
            "geometry_perimeter_std": 0.0,
            "geometry_aspect_ratio_mean": 0.0,
            "geometry_eccentricity_mean": 0.0,
            "geometry_solidity_mean": 0.0,
            "geometry_extent_mean": 0.0,
        }

    return {
        "geometry_area_mean": float(np.mean(areas)),
        "geometry_area_std": float(np.std(areas)),
        "geometry_perimeter_mean": float(np.mean(perimeters)),
        "geometry_perimeter_std": float(np.std(perimeters)),
        "geometry_aspect_ratio_mean": float(np.mean(aspect_ratios)),
        "geometry_eccentricity_mean": float(np.mean(eccentricities)),
        "geometry_solidity_mean": float(np.mean(solidities)),
        "geometry_extent_mean": float(np.mean(extents)),
    }


def extract_edge_density(edges, mask):
    """
    1 fitur:
    Persentase piksel tepi di dalam area objek.
    """
    foreground = mask > 0

    if not np.any(foreground):
        return {"edge_density": 0.0}

    edge_pixels = edges[foreground] > 0
    density = np.sum(edge_pixels) / np.sum(foreground)

    return {"edge_density": float(density)}


def extract_features(rgb, mask, edges):
    """
    Menggabungkan seluruh kelompok menjadi tepat 51 fitur.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    features = {}

    features.update(extract_grayscale_features(gray, mask))
    features.update(extract_color_features(rgb, mask))
    features.update(extract_glcm_features(gray, mask))
    features.update(extract_geometry_features(mask))
    features.update(extract_edge_density(edges, mask))

    # Pastikan seluruh fitur memiliki nilai numerik valid.
    for key, value in features.items():
        if not np.isfinite(value):
            features[key] = 0.0

    if len(features) != 51:
        raise ValueError(
            f"Jumlah fitur seharusnya 51, tetapi ditemukan {len(features)}"
        )

    return features
