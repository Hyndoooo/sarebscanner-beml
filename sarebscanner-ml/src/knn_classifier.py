
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def create_knn_model(
    n_neighbors=3,
    weights="uniform",
    metric="euclidean",
):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric,
            ),
        ),
    ])
