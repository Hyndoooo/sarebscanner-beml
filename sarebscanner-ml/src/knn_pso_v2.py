"""
KNN + PSO versi 2.

Perbedaan dari versi 1:
- Nilai k dibatasi minimal 5 (K_OPTIONS), karena pada k=1 probabilitas KNN
  selalu 0% atau 100% sehingga tidak bisa dipakai sebagai tingkat keyakinan.
- PSO memilih: subset fitur, k, pembobotan (uniform/distance), dan metrik jarak.
- Fitness = rata-rata F1-macro validasi silang pada DATA LATIH saja.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = Path("dataset/processed/features.csv")
LABELS_PATH = Path("dataset/processed/labels.csv")

CLASS_NAMES = {0: "Bagus", 1: "Sedang", 2: "Kurang Baik"}

RANDOM_STATE = 42
TEST_SIZE = 0.20

K_OPTIONS = [5, 7, 9, 11, 13, 15, 17, 19, 21]
WEIGHT_OPTIONS = ["uniform", "distance"]
METRIC_OPTIONS = ["euclidean", "manhattan"]


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def load_data(features_path=FEATURES_PATH, labels_path=LABELS_PATH):
    """Mengembalikan (image_path, X, y, feature_names)."""
    features_df = pd.read_csv(features_path)
    labels_df = pd.read_csv(labels_path)

    data = features_df.merge(
        labels_df[["image_path", "label_id"]],
        on="image_path",
        how="inner",
        validate="one_to_one",
    )

    names = [c for c in features_df.columns if c != "image_path"]
    X = data[names].replace([np.inf, -np.inf], np.nan)
    y = data["label_id"].astype(int)

    if set(y.unique()) != {0, 1, 2}:
        raise ValueError(f"Label harus 0, 1, 2. Ditemukan: {sorted(y.unique())}")

    return data["image_path"], X, y, names


def split_data(X, y, paths):
    """Pembagian yang SAMA untuk model KNN dan pohon keputusan."""
    return train_test_split(
        X, y, paths,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------

def build_pipeline(k, weights, metric):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)),
    ])


# ------------------------------------------------------------------
# PSO
# ------------------------------------------------------------------

class PSO:
    """PSO sederhana; posisi partikel dibatasi pada [0, 1]."""

    def __init__(self, dim, n_particles=20, n_iter=30, w=0.7, c1=1.5, c2=1.5,
                 v_max=0.3, seed=RANDOM_STATE):
        self.dim, self.n, self.iters = dim, n_particles, n_iter
        self.w, self.c1, self.c2, self.v_max = w, c1, c2, v_max
        self.rng = np.random.default_rng(seed)

    def run(self, fitness, verbose=True):
        x = self.rng.random((self.n, self.dim))
        v = (self.rng.random((self.n, self.dim)) - 0.5) * self.v_max
        pbest, pbest_f = x.copy(), np.full(self.n, -np.inf)
        gbest, gbest_f = x[0].copy(), -np.inf
        history = []

        for it in range(self.iters):
            f = np.array([fitness(p) for p in x])
            better = f > pbest_f
            pbest[better], pbest_f[better] = x[better], f[better]

            i = int(np.argmax(pbest_f))
            if pbest_f[i] > gbest_f:
                gbest, gbest_f = pbest[i].copy(), float(pbest_f[i])

            history.append({"iter": it + 1, "best": gbest_f, "mean": float(f.mean())})
            if verbose:
                print(f"[PSO] iterasi {it + 1:>3}/{self.iters}  "
                      f"terbaik={gbest_f:.4f}  rata-rata={f.mean():.4f}")

            r1, r2 = self.rng.random((2, self.n, self.dim))
            v = self.w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x)
            v = np.clip(v, -self.v_max, self.v_max)
            x = np.clip(x + v, 0.0, 1.0)

        return gbest, gbest_f, history


def _pick(options, u):
    return options[min(int(u * len(options)), len(options) - 1)]


def decode(x, n_features, n_select):
    """Partikel -> parameter. Dimensi: n_features skor + k + bobot + metrik."""
    scores = np.asarray(x[:n_features])
    idx = sorted(int(i) for i in np.argsort(-scores)[:n_select])
    return {
        "feature_idx": idx,
        "k": _pick(K_OPTIONS, x[n_features]),
        "weights": _pick(WEIGHT_OPTIONS, x[n_features + 1]),
        "metric": _pick(METRIC_OPTIONS, x[n_features + 2]),
    }


def make_fitness(X, y, n_select, folds=5, seed=RANDOM_STATE):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    _, counts = np.unique(y, return_counts=True)
    folds = int(max(2, min(folds, counts.min())))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cache = {}

    def fitness(x):
        p = decode(x, X.shape[1], n_select)
        key = (tuple(p["feature_idx"]), p["k"], p["weights"], p["metric"])
        if key not in cache:
            model = build_pipeline(p["k"], p["weights"], p["metric"])
            cache[key] = float(cross_val_score(
                model, X[:, p["feature_idx"]], y, cv=cv, scoring="f1_macro"
            ).mean())
        return cache[key]

    return fitness
