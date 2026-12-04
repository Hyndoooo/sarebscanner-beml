"""
Melatih pohon keputusan untuk menurunkan ambang dan aturan (komponen BELAJAR
dari modul rekomendasi). Input: fitur numerik (51 fitur), bukan citra.

Menjalankan (setelah train_v2.py):
    python train_recommender.py

Keluaran:
    models/recommendation_rules.json
    outputs/evaluation/recommendation_rules.txt   (aturan terbaca manusia)
    outputs/evaluation/decision_tree.png          (gambar pohon untuk laporan)
    outputs/evaluation/recommender_metrics.json   (akurasi pohon + fidelity ke KNN)
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.knn_pso_v2 import CLASS_NAMES, RANDOM_STATE, load_data, split_data

MODELS_DIR = Path("models")
EVAL_DIR = Path("outputs/evaluation")


def extract_rules(tree, names):
    t = tree.tree_
    rules = []

    def walk(node, conds):
        if t.children_left[node] == t.children_right[node]:  # daun
            val = t.value[node][0].astype(float)
            probs = val / val.sum()
            ci = int(np.argmax(probs))
            class_id = int(tree.classes_[ci])
            rules.append({
                "id": f"R{len(rules) + 1}",
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "purity": float(probs[ci]),
                "support": int(t.n_node_samples[node]),
                "conditions": conds,
            })
            return
        f = names[t.feature[node]]
        thr = float(t.threshold[node])
        walk(t.children_left[node], conds + [{"feature": f, "op": "<=", "threshold": thr}])
        walk(t.children_right[node], conds + [{"feature": f, "op": ">", "threshold": thr}])

    walk(0, [])
    return rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="dataset/processed/features.csv")
    ap.add_argument("--labels", default="dataset/processed/labels.csv")
    ap.add_argument("--max-depth", type=int, default=4)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SAREBSCANNER - PELATIHAN POHON KEPUTUSAN (REKOMENDASI)")
    print("=" * 60)

    paths, X, y, names = load_data(args.features, args.labels)
    X_tr, X_te, y_tr, y_te, _, _ = split_data(X, y, paths)  # split SAMA dengan KNN

    median = X_tr.median()
    X_tr_f = X_tr.fillna(median)
    X_te_f = X_te.fillna(median)

    tree = DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_leaf=max(10, int(0.01 * len(X_tr))),
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ).fit(X_tr_f, y_tr)

    tree_pred = tree.predict(X_te_f)
    tree_acc = float(accuracy_score(y_te, tree_pred))

    # Fidelity terhadap KNN-PSO v2: seberapa sering pohon sepakat dengan model utama.
    knn = joblib.load(MODELS_DIR / "knn_pso_v2.joblib")
    meta = json.load(open(MODELS_DIR / "model_meta_v2.json", encoding="utf-8"))
    knn_pred = knn.predict(X_te[meta["selected_features"]])
    fidelity = float(np.mean(tree_pred == knn_pred))

    print(f"Akurasi pohon (data uji)       : {tree_acc:.4f}")
    print(f"Fidelity terhadap KNN-PSO v2   : {fidelity:.4f}")

    rules = extract_rules(tree, names)
    bagus_rules = [r for r in rules if r["class_name"] == "Bagus"]
    print(f"Jumlah aturan: {len(rules)}   (kelas Bagus: {len(bagus_rules)})")
    if not bagus_rules:
        print("PERINGATAN: tidak ada daun berkelas Bagus; mesin memakai profil rata-rata kelas.")

    # Statistik data latih
    feature_std = {n: float(X_tr_f[n].std(ddof=0)) for n in names}
    class_stats = {}
    for cid, cname in CLASS_NAMES.items():
        sub = X_tr_f[y_tr == cid]
        class_stats[cname] = {n: float(sub[n].mean()) for n in names}

    out = {
        "version": "tree-v1",
        "target_class_name": "Bagus",
        "tree": {"max_depth": args.max_depth, "n_leaves": int(tree.get_n_leaves()),
                 "accuracy_test": tree_acc, "fidelity_to_knn": fidelity},
        "rules": rules,
        "feature_std": feature_std,
        "class_stats": class_stats,
    }
    with open(MODELS_DIR / "recommendation_rules.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    with open(EVAL_DIR / "recommendation_rules.txt", "w", encoding="utf-8") as f:
        f.write(export_text(tree, feature_names=names))
    with open(EVAL_DIR / "recommender_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out["tree"], f, indent=2)

    plt.figure(figsize=(22, 10))
    plot_tree(tree, feature_names=names,
              class_names=[CLASS_NAMES[int(c)] for c in tree.classes_],
              filled=True, fontsize=7, impurity=False)
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "decision_tree.png", dpi=150)
    plt.close()

    print("\nTersimpan: models/recommendation_rules.json")
    print("Aturan terbaca: outputs/evaluation/recommendation_rules.txt")
    print("Gambar pohon  : outputs/evaluation/decision_tree.png")


if __name__ == "__main__":
    main()
