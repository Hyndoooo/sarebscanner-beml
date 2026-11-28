
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


class PSOKNNOptimizer:

    def __init__(
        self,
        n_particles=8,
        max_iter=10,
        cv=3,
        random_state=42,
    ):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.cv = cv
        self.random_state = random_state

        self.best_position = None
        self.best_fitness = -np.inf
        self.best_params = None
        self.best_mask = None
        self.history = []

        self.rng = np.random.default_rng(random_state)

    # =====================================================
    # DECODE POSISI PARTIKEL
    # =====================================================

    def decode_position(self, position):

        n_features = len(position) - 3

        # Seleksi fitur biner
        mask = position[:n_features] >= 0

        # Minimal satu fitur harus dipilih
        if not np.any(mask):
            mask[np.argmax(position[:n_features])] = True

        # Parameter KNN
        k = int(round(position[n_features]))
        k = max(1, min(15, k))

        weights = (
            "distance"
            if position[n_features + 1] >= 0.5
            else "uniform"
        )

        metric = (
            "manhattan"
            if position[n_features + 2] >= 0.5
            else "euclidean"
        )

        return mask, {
            "n_neighbors": k,
            "weights": weights,
            "metric": metric,
        }

    # =====================================================
    # FUNGSI FITNESS
    # =====================================================

    def fitness(self, position, X, y):

        mask, params = self.decode_position(position)

        X_selected = X[:, mask]

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "knn",
                KNeighborsClassifier(**params),
            ),
        ])

        cv_split = StratifiedKFold(
            n_splits=self.cv,
            shuffle=True,
            random_state=self.random_state,
        )

        scores = cross_val_score(
            model,
            X_selected,
            y,
            cv=cv_split,
            scoring="f1_macro",
            n_jobs=1,
        )

        mean_score = float(np.mean(scores))

        # Penalti kecil terhadap jumlah fitur
        feature_penalty = 0.001 * (
            np.sum(mask) / len(mask)
        )

        return mean_score - feature_penalty

    # =====================================================
    # OPTIMASI PARTICLE SWARM OPTIMIZATION
    # =====================================================

    def optimize(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        n_features = X.shape[1]
        dimensions = n_features + 3

        # Batas posisi partikel
        lower = np.array(
            [-2.0] * n_features + [1.0, 0.0, 0.0]
        )

        upper = np.array(
            [2.0] * n_features + [15.0, 1.0, 1.0]
        )

        # Inisialisasi posisi dan kecepatan
        positions = self.rng.uniform(
            lower,
            upper,
            size=(self.n_particles, dimensions),
        )

        velocities = self.rng.uniform(
            -0.5,
            0.5,
            size=(self.n_particles, dimensions),
        )

        personal_best_positions = positions.copy()

        personal_best_scores = np.full(
            self.n_particles,
            -np.inf,
        )

        global_best_position = None
        global_best_score = -np.inf

        # Parameter PSO
        inertia = 0.7
        cognitive = 1.5
        social = 1.5

        # Iterasi optimasi
        for iteration in range(self.max_iter):

            print(
                f"\nPSO Iterasi {iteration + 1}/{self.max_iter}"
            )

            # Evaluasi setiap partikel
            for particle in range(self.n_particles):

                score = self.fitness(
                    positions[particle],
                    X,
                    y,
                )

                print(
                    f"  Partikel {particle + 1}: "
                    f"Fitness = {score:.5f}"
                )

                # Personal best
                if score > personal_best_scores[particle]:

                    personal_best_scores[particle] = score

                    personal_best_positions[particle] = (
                        positions[particle].copy()
                    )

                # Global best
                if score > global_best_score:

                    global_best_score = score

                    global_best_position = (
                        positions[particle].copy()
                    )

            # Perbarui posisi dan kecepatan
            for particle in range(self.n_particles):

                r1 = self.rng.random(dimensions)
                r2 = self.rng.random(dimensions)

                velocities[particle] = (
                    inertia * velocities[particle]
                    + cognitive
                    * r1
                    * (
                        personal_best_positions[particle]
                        - positions[particle]
                    )
                    + social
                    * r2
                    * (
                        global_best_position
                        - positions[particle]
                    )
                )

                positions[particle] += velocities[particle]

                positions[particle] = np.clip(
                    positions[particle],
                    lower,
                    upper,
                )

            # Simpan riwayat optimasi
            self.history.append({
                "iteration": iteration + 1,
                "best_fitness": float(global_best_score),
            })

            print(
                f"Fitness terbaik sementara: "
                f"{global_best_score:.5f}"
            )

        # Simpan hasil terbaik
        self.best_position = global_best_position

        self.best_fitness = float(global_best_score)

        self.best_mask, self.best_params = (
            self.decode_position(global_best_position)
        )

        return {
            "best_fitness": self.best_fitness,
            "selected_features": self.best_mask,
            "params": self.best_params,
            "history": self.history,
        }
