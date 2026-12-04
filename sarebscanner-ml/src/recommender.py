"""
Mesin rekomendasi SarebScanner (input: fitur NUMERIK, bukan citra).

Dua komponen AI:
1. BELAJAR  - pohon keputusan (train_recommender.py) menurunkan ambang dan aturan
             dari data fitur. Disimpan di models/recommendation_rules.json.
2. MENALAR  - mesin inferensi berbasis Certainty Factor (CF, gaya MYCIN):
             * Aturan "profil Bagus" diambil dari daun pohon berkelas Bagus.
             * Aturan yang paling dekat dengan sampel dipilih.
             * Tiap syarat yang dilanggar menjadi BUKTI dengan
               CF_bukti = 1 - exp(-selisih / simpangan_baku_fitur).
             * CF_penyebab = CF_aturan x CF_bukti, dengan CF_aturan = kemurnian daun.
             * Beberapa bukti pada kelompok penyebab yang sama digabung:
               CF = CF1 + CF2 x (1 - CF1).
             * Penyebab diurutkan menurut CF, lalu templat teks mengisi rekomendasi.

Catatan: kelompok penyebab dan teks rekomendasi adalah pengetahuan domain yang
ditulis manual (bagian KATALOG di bawah); angka ambangnya berasal dari data.
Teks bersifat umum; sesuaikan dengan standar mutu beras (mis. SNI 6128).
"""
import json
import math
from pathlib import Path

CF_MIN = 0.25       # penyebab dengan CF di bawah ini tidak ditampilkan
MAX_CAUSES = 4

# ----------------------------------------------------------------------
# KATALOG (pengetahuan domain)
# ----------------------------------------------------------------------

_PROP_ID = {"contrast": "kontras", "dissimilarity": "disimilaritas",
            "homogeneity": "homogenitas", "energy": "energi"}


def feature_label(f: str) -> str:
    fixed = {
        "gray_mean": "Rata-rata kecerahan (grayscale)",
        "gray_std": "Variasi kecerahan",
        "gray_median": "Median kecerahan",
        "gray_min": "Kecerahan terendah",
        "gray_max": "Kecerahan tertinggi",
        "gray_entropy": "Entropi tekstur",
        "hsv_h_mean": "Rata-rata rona warna (hue)",
        "hsv_h_std": "Variasi rona warna",
        "hsv_s_mean": "Rata-rata kejenuhan warna",
        "hsv_s_std": "Variasi kejenuhan warna",
        "hsv_v_mean": "Rata-rata kecerahan warna (value)",
        "hsv_v_std": "Variasi kecerahan warna",
        "geometry_area_mean": "Luas rata-rata objek",
        "geometry_area_std": "Variasi luas objek",
        "geometry_perimeter_mean": "Keliling rata-rata objek",
        "geometry_perimeter_std": "Variasi keliling objek",
        "geometry_aspect_ratio_mean": "Rasio panjang-lebar objek",
        "geometry_eccentricity_mean": "Kelonjongan objek (eksentrisitas)",
        "geometry_solidity_mean": "Kepadatan bentuk objek (solidity)",
        "geometry_extent_mean": "Kepadatan terhadap kotak pembatas (extent)",
        "edge_density": "Kepadatan tepi",
    }
    if f in fixed:
        return fixed[f]
    if f.startswith("rgb_"):
        _, ch, stat = f.split("_")
        nama = {"r": "merah", "g": "hijau", "b": "biru"}[ch]
        return f"{'Rata-rata' if stat == 'mean' else 'Variasi'} warna {nama}"
    if f.startswith("glcm_"):
        parts = f.split("_")
        return f"Tekstur GLCM {_PROP_ID.get(parts[1], parts[1])} (sudut {parts[-1]})"
    return f


def group_of(f: str) -> str:
    if f in ("geometry_area_mean", "geometry_perimeter_mean",
             "geometry_area_std", "geometry_perimeter_std"):
        return "ukuran"
    if f.startswith("geometry_"):
        return "bentuk"
    if f == "edge_density":
        return "tepi"
    if f.startswith("glcm_") or f == "gray_entropy":
        return "tekstur"
    if f in ("gray_std", "rgb_r_std", "rgb_g_std", "rgb_b_std",
             "hsv_h_std", "hsv_s_std", "hsv_v_std"):
        return "warna_seragam"
    if f in ("gray_mean", "gray_median", "gray_min", "gray_max", "hsv_v_mean"):
        return "kecerahan"
    return "warna"


CAUSES = {
    "bentuk": {
        "title": "Bentuk butir menyimpang dari profil mutu Bagus",
        "explain": ("Ukuran bentuk objek (rasio panjang-lebar, kepadatan bentuk, "
                    "kelonjongan) berbeda dari sampel Bagus. Pola ini sering "
                    "berkaitan dengan butir patah atau tidak utuh."),
        "advice": [
            "Sortir atau ayak untuk memisahkan butir patah dan menir sebelum pengemasan.",
            "Periksa pengaturan mesin penggiling (celah rol dan kecepatan) agar butir tidak mudah patah.",
        ],
    },
    "ukuran": {
        "title": "Ukuran butir menyimpang atau tidak seragam",
        "explain": ("Luas dan keliling objek berbeda dari profil Bagus, yang bisa "
                    "menandakan campuran butir utuh dan patah atau campuran lot."),
        "advice": [
            "Lakukan grading ukuran dengan ayakan.",
            "Pastikan sampel tidak tercampur lot atau varietas yang berbeda.",
        ],
    },
    "warna_seragam": {
        "title": "Warna butir tidak seragam",
        "explain": ("Sebaran warna dan kecerahan antarbutir lebih lebar daripada "
                    "sampel Bagus, misalnya karena butir kuning, berkapur, atau rusak."),
        "advice": [
            "Pisahkan butir kuning, berkapur, atau rusak (sortir warna atau manual).",
            "Hindari mencampur beras dari lot yang berbeda.",
        ],
    },
    "warna": {
        "title": "Warna dominan menyimpang",
        "explain": "Warna rata-rata sampel berbeda dari profil Bagus.",
        "advice": [
            "Periksa kondisi penyimpanan (kelembapan, suhu, lama simpan) karena dapat mengubah warna beras.",
            "Bandingkan dengan sampel acuan varietas yang sama dan pencahayaan yang sama.",
        ],
    },
    "kecerahan": {
        "title": "Kecerahan butir menyimpang",
        "explain": "Tingkat kecerahan sampel berbeda dari profil Bagus (misalnya terlihat kusam).",
        "advice": [
            "Beras kusam sering dipengaruhi lama simpan dan kadar air; periksa kondisi gudang.",
            "Pertimbangkan penyosohan ulang bila memungkinkan.",
        ],
    },
    "tekstur": {
        "title": "Tekstur permukaan menyimpang",
        "explain": ("Pola tekstur permukaan berbeda dari sampel Bagus, misalnya "
                    "permukaan lebih kasar, berkapur, atau tidak merata."),
        "advice": [
            "Periksa kadar air dan proses pengeringan (butir berkapur atau retak rambut mengubah tekstur).",
            "Periksa derajat sosoh dan sisa dedak pada permukaan butir.",
        ],
    },
    "tepi": {
        "title": "Tepi dan kontur butir tidak halus",
        "explain": "Kepadatan tepi berbeda dari profil Bagus, yang bisa menandakan retak atau permukaan rusak.",
        "advice": [
            "Periksa kemungkinan retak atau kerusakan permukaan akibat pengeringan atau penggilingan.",
        ],
    },
}

GENERIC_ADVICE_LOW_CERTAINTY = (
    "Ambil ulang foto dengan pencahayaan merata, latar polos, dan butir tidak bertumpuk "
    "untuk memastikan hasil."
)
ADVICE_BAGUS = "Pertahankan kondisi penyimpanan dan proses penggilingan yang sekarang."


def cf_label(cf: float) -> str:
    if cf >= 0.7:
        return "Tinggi"
    if cf >= 0.4:
        return "Sedang"
    return "Rendah"


def combine_cf(a: float, b: float) -> float:
    """Gabungan dua CF positif: a + b(1-a)."""
    return a + b * (1.0 - a)


# ----------------------------------------------------------------------
# MESIN INFERENSI
# ----------------------------------------------------------------------

class Recommender:
    def __init__(self, rules_path):
        with open(Path(rules_path), "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.feature_std = self.data["feature_std"]
        self.class_stats = self.data["class_stats"]
        self.rules = self.data["rules"]
        self.target = self.data.get("target_class_name", "Bagus")

    # --- bantu ---
    def _gap(self, feature: str, value: float, threshold: float) -> float:
        std = self.feature_std.get(feature) or 0.0
        if std <= 1e-12:
            std = 1.0
        return abs(value - threshold) / std

    @staticmethod
    def _violated(cond: dict, value: float) -> bool:
        if cond["op"] == "<=":
            return value > cond["threshold"]
        return value <= cond["threshold"]

    def _best_target_rule(self, features: dict):
        best = None
        for rule in self.rules:
            if rule["class_name"] != self.target:
                continue
            violations, score = [], 0.0
            for cond in rule["conditions"]:
                v = features.get(cond["feature"])
                if v is None:
                    continue
                if self._violated(cond, v):
                    gap = self._gap(cond["feature"], v, cond["threshold"])
                    violations.append((cond, v, gap))
                    score += gap
            key = (score, -rule["purity"])
            if best is None or key < best[0]:
                best = (key, rule, violations)
        return best

    def _profile_evidence(self, features: dict):
        """Cadangan bila tidak ada aturan Bagus yang relevan: bandingkan dengan rata-rata kelas Bagus."""
        stats = self.class_stats.get(self.target, {})
        out = []
        for f, mean in stats.items():
            v = features.get(f)
            if v is None:
                continue
            gap = self._gap(f, v, mean)
            if gap >= 1.0:
                out.append(({"feature": f, "op": "<=" if v > mean else ">", "threshold": mean},
                            v, gap))
        out.sort(key=lambda t: -t[2])
        return out[:8]

    # --- API ---
    def explain(self, features: dict, grade: str) -> dict:
        if grade == self.target:
            return {
                "status": "memenuhi_standar",
                "summary": "Fitur sampel sesuai dengan profil mutu Bagus.",
                "target_class": self.target,
                "rule_id": None,
                "causes": [],
                "recommendations": [ADVICE_BAGUS],
            }

        best = self._best_target_rule(features)
        rule_cf, rule_id, violations = 0.8, None, []
        if best is not None:
            _, rule, violations = best
            rule_cf = max(0.5, min(1.0, rule["purity"]))
            rule_id = rule["id"]

        if not violations:
            violations = self._profile_evidence(features)
            rule_id = None

        groups = {}
        for cond, value, gap in violations:
            evidence_cf = 1.0 - math.exp(-gap)
            cf = rule_cf * evidence_cf
            g = group_of(cond["feature"])
            entry = groups.setdefault(g, {"cf": 0.0, "details": []})
            entry["cf"] = combine_cf(entry["cf"], cf)
            entry["details"].append({
                "feature": cond["feature"],
                "label": feature_label(cond["feature"]),
                "value": round(float(value), 4),
                "limit": round(float(cond["threshold"]), 4),
                "direction": "terlalu tinggi" if value > cond["threshold"] else "terlalu rendah",
                "gap_std": round(float(gap), 2),
            })

        causes = []
        for g, entry in groups.items():
            if entry["cf"] < CF_MIN:
                continue
            info = CAUSES[g]
            entry["details"].sort(key=lambda d: -d["gap_std"])
            causes.append({
                "key": g,
                "title": info["title"],
                "explanation": info["explain"],
                "cf": round(entry["cf"], 3),
                "level": cf_label(entry["cf"]),
                "details": entry["details"][:4],
            })
        causes.sort(key=lambda c: -c["cf"])
        causes = causes[:MAX_CAUSES]

        advice, seen = [], set()
        for c in causes:
            for text in CAUSES[c["key"]]["advice"]:
                if text not in seen:
                    seen.add(text)
                    advice.append(text)
        if not causes or causes[0]["cf"] < 0.4:
            advice.append(GENERIC_ADVICE_LOW_CERTAINTY)

        if causes:
            top = ", ".join(c["title"].lower() for c in causes[:2])
            summary = f"Mutu {grade} terutama dipengaruhi oleh: {top}."
        else:
            summary = (f"Mutu {grade}, tetapi tidak ada penyebab tunggal yang menonjol "
                       f"dibanding profil Bagus.")

        return {
            "status": "belum_standar",
            "summary": summary,
            "target_class": self.target,
            "rule_id": rule_id,
            "causes": causes,
            "recommendations": advice,
        }
