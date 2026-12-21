"""Pelatihan model Random Forest Multi-Waduk, evaluasi multi-run (10 run) dengan
uji signifikansi statistik, perbandingan baseline classifier, studi parameter GLCM,
dan visualisasi hasil evaluasi (matplotlib) untuk Tugas Besar PCD.

Jalankan dari folder utama:
    python -m src.latih_dan_evaluasi
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.stats import ttest_rel, wilcoxon
from shapely.geometry import shape
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.fitur_pcd import (
    NAMA_FITUR_LENGKAP,
    NAMA_FITUR_SPEKTRAL,
    NAMA_KELAS,
    WARNA_KELAS_HEX,
    baca_citra_sentinel2,
    buat_mask_kualitas,
    buat_rgb_tampilan,
)

ROOT = Path(__file__).resolve().parents[1]
CITRA_DIR = ROOT / "dataset/citra_satelit"
SAMPEL_DIR = ROOT / "dataset/sampel_anotasi"
OUT_MODEL = ROOT / "hasil/model"
OUT_SAMPEL = ROOT / "hasil/visualisasi_sampel"
OUT_EVAL = ROOT / "hasil/evaluasi"

N_RUNS = 10
SEEDS = list(range(42, 42 + N_RUNS))

DAFTAR_CITRA = [
    ("cirata_20250505", "Cirata", "2025-05-05"),
    ("cirata_20260622", "Cirata", "2026-06-22"),
    ("saguling_20250724", "Saguling", "2025-07-24"),
    ("jatiluhur_20250905", "Jatiluhur", "2025-09-05"),
]


def hitung_metrik_4kelas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Menghitung Confusion Matrix 4x4, OA, Kappa, Macro-F1, metrik Alga/Gulma, dan false positive."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    kelas_hadir = sorted(set(int(v) for v in y_true))
    oa = float(np.trace(cm) / max(len(y_true), 1))
    kappa = float(cohen_kappa_score(y_true, y_pred)) if len(kelas_hadir) > 1 else 1.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=kelas_hadir, average="macro", zero_division=0))

    p_alga = float(precision_score(y_true == 2, y_pred == 2, zero_division=0))
    r_alga = float(recall_score(y_true == 2, y_pred == 2, zero_division=0))
    f1_alga = float(f1_score(y_true == 2, y_pred == 2, zero_division=0))

    fp_bersih_kja = int(cm[0, 3])
    total_bersih = int(cm[0].sum())
    fp_keruh_alga = int(cm[1, 2])
    total_keruh = int(cm[1].sum())
    fp_kja_alga = int(cm[3, 2])
    total_kja = int(cm[3].sum())

    return {
        "confusion_matrix": cm.tolist(),
        "overall_accuracy": oa,
        "kappa": kappa,
        "macro_f1": macro_f1,
        "precision_alga": p_alga,
        "recall_alga": r_alga,
        "f1_alga": f1_alga,
        "fp_bersih_kja": fp_bersih_kja,
        "total_bersih": total_bersih,
        "fp_keruh_alga": fp_keruh_alga,
        "total_keruh": total_keruh,
        "fp_kja_alga": fp_kja_alga,
        "total_kja": total_kja,
        "jumlah_sampel": int(len(y_true)),
    }


def agregasi_multi_run(daftar: List[dict]) -> dict:
    """Merangkum hasil N run menjadi mean, std, median, min, max, dan rata-rata confusion matrix."""
    def stats(key: str) -> Tuple[float, float, float, float, float]:
        vals = np.array([d[key] for d in daftar], dtype=np.float64)
        return (
            round(float(np.mean(vals)), 4),
            round(float(np.std(vals, ddof=1)), 4),
            round(float(np.median(vals)), 4),
            round(float(np.min(vals)), 4),
            round(float(np.max(vals)), 4),
        )

    oa_m, oa_s, oa_med, oa_min, oa_max = stats("overall_accuracy")
    f1_m, f1_s, f1_med, f1_min, f1_max = stats("macro_f1")
    kp_m, kp_s, kp_med, kp_min, kp_max = stats("kappa")
    pa_m, pa_s, _, _, _ = stats("precision_alga")
    ra_m, ra_s, _, _, _ = stats("recall_alga")
    fa_m, fa_s, _, _, _ = stats("f1_alga")

    bk_vals = np.array([d["fp_bersih_kja"] for d in daftar], dtype=np.float64)
    ka_vals = np.array([d["fp_keruh_alga"] for d in daftar], dtype=np.float64)
    ja_vals = np.array([d["fp_kja_alga"] for d in daftar], dtype=np.float64)
    cm_mean = np.mean([d["confusion_matrix"] for d in daftar], axis=0)

    return {
        "n_runs": len(daftar),
        "jumlah_sampel": daftar[0]["jumlah_sampel"],
        "overall_accuracy": oa_m,
        "overall_accuracy_std": oa_s,
        "overall_accuracy_median": oa_med,
        "overall_accuracy_min": oa_min,
        "overall_accuracy_max": oa_max,
        "macro_f1": f1_m,
        "macro_f1_std": f1_s,
        "macro_f1_median": f1_med,
        "macro_f1_min": f1_min,
        "macro_f1_max": f1_max,
        "kappa": kp_m,
        "kappa_std": kp_s,
        "kappa_median": kp_med,
        "kappa_min": kp_min,
        "kappa_max": kp_max,
        "precision_alga": pa_m,
        "precision_alga_std": pa_s,
        "recall_alga": ra_m,
        "recall_alga_std": ra_s,
        "f1_alga": fa_m,
        "f1_alga_std": fa_s,
        "bersih_ke_kja_mean": round(float(np.mean(bk_vals)), 1),
        "bersih_ke_kja_std": round(float(np.std(bk_vals, ddof=1)), 1),
        "total_bersih": daftar[0]["total_bersih"],
        "keruh_ke_alga_mean": round(float(np.mean(ka_vals)), 1),
        "total_keruh": daftar[0]["total_keruh"],
        "keramba_ke_alga_mean": round(float(np.mean(ja_vals)), 1),
        "keramba_ke_alga_std": round(float(np.std(ja_vals, ddof=1)), 1),
        "total_kja": daftar[0]["total_kja"],
        "confusion_matrix": np.round(cm_mean, 1).tolist(),
        "per_run_oa": [round(float(d["overall_accuracy"]), 4) for d in daftar],
        "per_run_macro_f1": [round(float(d["macro_f1"]), 4) for d in daftar],
        "per_run_kappa": [round(float(d["kappa"]), 4) for d in daftar],
    }


def uji_statistik_berpasangan(skor_a: List[float], skor_b: List[float]) -> dict:
    """Menghitung selisih rata-rata, paired t-test, dan Wilcoxon signed-rank test antar 10 run."""
    a = np.asarray(skor_a, dtype=np.float64)
    b = np.asarray(skor_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {"selisih_rata_rata": 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0, "signifikan_005": False}
    _, p_t = ttest_rel(a, b)
    try:
        _, p_w = wilcoxon(a, b)
    except ValueError:
        p_w = float(p_t)
    return {
        "selisih_rata_rata": round(mean_diff, 4),
        "p_ttest": float(f"{p_t:.6g}"),
        "p_wilcoxon": float(f"{p_w:.6g}"),
        "signifikan_005": bool(p_t < 0.05),
    }


def ekstrak_batch_fitur(
    patches_arr: np.ndarray,
    lo: float,
    hi: float,
    levels: int = 16,
    window: int = 5,
) -> np.ndarray:
    """Ekstraksi batch 16 fitur (10 spektral + 6 tekstur) pada array patch (N, H, W, 6) secara vektorisasi."""
    h_in = patches_arr.shape[1]
    pad = (h_in - window) // 2
    sub = patches_arr[:, pad : h_in - pad, pad : h_in - pad, :] if pad > 0 else patches_arr
    c = window // 2

    b2 = sub[:, c, c, 0]
    b3 = sub[:, c, c, 1]
    b4 = sub[:, c, c, 2]
    b8 = sub[:, c, c, 3]
    b11 = sub[:, c, c, 4]

    ndvi = (b8 - b4) / (b8 + b4)
    mndwi = (b3 - b11) / (b3 + b11)
    ndwi = (b3 - b8) / (b3 + b8)
    fai_k = (835.0 - 665.0) / (1610.0 - 665.0)
    fai = b8 - (b4 + (b11 - b4) * fai_k)
    spec = np.column_stack([ndvi, fai, mndwi, ndwi, b3 - b2, b4 - b2, b8 - b11, b3, b4, b8])

    win_r = sub[..., 3]
    rentang = max(hi - lo, 1e-6)
    win_q = np.rint(np.clip(((win_r - lo) / rentang) * (levels - 1), 0, levels - 1))
    diff_h = np.abs(win_q[:, :, :-1] - win_q[:, :, 1:]).reshape(len(win_q), -1)
    diff_v = np.abs(win_q[:, :-1, :] - win_q[:, 1:, :]).reshape(len(win_q), -1)
    diffs = np.concatenate([diff_h, diff_v], axis=1)

    contrast = np.mean(diffs * diffs, axis=1)
    dissimilarity = np.mean(diffs, axis=1)
    homogeneity = np.mean(1.0 / (1.0 + diffs * diffs), axis=1)
    std_q = np.std(win_q, axis=(1, 2))
    std_raw = np.std(win_r, axis=(1, 2))
    rng_raw = np.max(win_r, axis=(1, 2)) - np.min(win_r, axis=(1, 2))
    tex = np.column_stack([contrast, dissimilarity, homogeneity, std_q, std_raw, rng_raw])
    return np.hstack([spec, tex])


def augmentasi_batch_latih(
    patches_arr: np.ndarray,
    labels: np.ndarray,
    lo: float,
    hi: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Augmentasi fisik data latih secara vektorisasi: rotasi/flip 5x5 + variasi kabut tipis & iluminasi."""
    rng = np.random.default_rng(seed)
    faktor_kabut = np.array([1.0, 0.90, 0.75, 0.55, 0.25, 0.20], dtype=np.float64)

    aug_patches = [patches_arr]
    aug_labels = [labels.astype(np.int32)]

    # Ulang 1x untuk semua sampel, +2x tambahan untuk kelas minoritas (Air Keruh=1, KJA=3)
    idx_all = np.arange(len(labels))
    idx_min = np.where((labels == 1) | (labels == 3))[0]
    idx_aug = np.concatenate([idx_all, idx_min, idx_min])

    p_copy = patches_arr[idx_aug].copy()
    k_rots = rng.integers(0, 4, size=len(idx_aug))
    flips = rng.integers(0, 2, size=len(idx_aug))
    for k in (1, 2, 3):
        m = k_rots == k
        if m.any():
            p_copy[m] = np.rot90(p_copy[m], k=k, axes=(1, 2))
    m_flip = flips == 1
    if m_flip.any():
        p_copy[m_flip] = p_copy[m_flip, :, ::-1, :]

    haze = rng.uniform(-0.008, 0.032, size=(len(idx_aug), 1, 1, 1))
    scale = rng.uniform(0.92, 1.08, size=(len(idx_aug), 1, 1, 1))
    p_copy = np.clip(p_copy * scale + haze * faktor_kabut[None, None, None, :], 0.0001, 1.2)

    aug_patches.append(p_copy)
    aug_labels.append(labels[idx_aug].astype(np.int32))

    full_p = np.concatenate(aug_patches, axis=0)
    full_y = np.concatenate(aug_labels, axis=0)
    full_x = ekstrak_batch_fitur(full_p, lo, hi, levels=16, window=5)
    return full_x, full_y


def plot_peta_sampel_waduk(
    prefix: str,
    nama_waduk: str,
    tanggal: str,
    sr: np.ndarray,
    mask_q: np.ndarray,
    profile: dict,
    fitur_geo: List[dict],
) -> None:
    """Membuat visualisasi 1 citra waduk utuh beserta kotak/poligon sampel anotasi berwarna."""
    OUT_SAMPEL.mkdir(parents=True, exist_ok=True)
    rgb = buat_rgb_tampilan(sr, mask_q, gamma=0.55)
    inv_trans = ~profile["transform"]
    crs = profile["crs"]

    fig, ax = plt.subplots(figsize=(9.5, 8.5), dpi=160)
    ax.imshow(rgb)
    ax.set_title(
        f"Sebaran Poligon Sampel Anotasi - Waduk {nama_waduk} ({tanggal})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    for feat in fitur_geo:
        props = feat["properties"]
        cid = int(props["class_id"])
        sid = str(props["sample_id"])
        geom_utm = shape(transform_geom("EPSG:4326", crs, feat["geometry"]))
        polys = list(geom_utm.geoms) if geom_utm.geom_type == "MultiPolygon" else [geom_utm]
        warna = WARNA_KELAS_HEX[cid]

        xs_all, ys_all = [], []
        for poly in polys:
            coords = list(poly.exterior.coords)
            pts = [inv_trans * (x, y) for x, y in coords]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            xs_all.extend(xs)
            ys_all.extend(ys)
            ax.fill(xs, ys, facecolor=warna, alpha=0.35, edgecolor=warna, linewidth=2.0)

        cx = float(np.mean(xs_all))
        pad = 16
        rect = mpatches.Rectangle(
            (min(xs_all) - pad, min(ys_all) - pad),
            (max(xs_all) - min(xs_all)) + 2 * pad,
            (max(ys_all) - min(ys_all)) + 2 * pad,
            linewidth=1.5,
            edgecolor=warna,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            cx,
            min(ys_all) - pad - 6,
            sid,
            color="white",
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=warna, edgecolor="white", linewidth=0.6, alpha=0.9),
        )

    legenda = [mpatches.Patch(color=WARNA_KELAS_HEX[c], label=f"{c}: {NAMA_KELAS[c]}") for c in (0, 1, 2, 3)]
    ax.legend(handles=legenda, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    ax.set_xlabel("Kolom Piksel (1 piksel = 10 m)", fontsize=9)
    ax.set_ylabel("Baris Piksel (1 piksel = 10 m)", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_SAMPEL / f"sampel_{prefix}.png", bbox_inches="tight")
    plt.close(fig)


def buat_classifier(nama: str, seed: int):
    """Mengembalikan instance classifier dengan random_state sesuai nomor run."""
    if nama == "Random Forest":
        return RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1
        )
    if nama == "SVM (RBF)":
        return make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed)
        )
    if nama == "MLP":
        return make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=seed)
        )
    if nama == "Decision Tree (CART)":
        return DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed
        )
    if nama == "k-NN (k=5)":
        return make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")
        )
    raise ValueError(f"Classifier tidak dikenal: {nama}")


def plot_hasil_evaluasi(ringkasan: dict, importances: np.ndarray) -> None:
    """Membuat 5 grafik evaluasi lengkap dengan error bar (± SD) lintas 10 run."""
    OUT_EVAL.mkdir(parents=True, exist_ok=True)
    label_sumbu = [NAMA_KELAS[i] for i in range(4)]

    # 1. Confusion Matrix 4x4 berdampingan (Rata-rata 10 Run)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    pasangan = [
        ("Tanpa GLCM (10 Fitur Spektral)", np.array(ringkasan["cv_tanpa_glcm"]["confusion_matrix"])),
        ("Dengan GLCM + Tekstur (16 Fitur)", np.array(ringkasan["cv_dengan_glcm"]["confusion_matrix"])),
    ]
    for ax, (judul, cm) in zip(axes, pasangan):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(judul, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(label_sumbu, rotation=22, ha="right", fontsize=9)
        ax.set_yticklabels(label_sumbu, fontsize=9)
        ax.set_xlabel("Prediksi Model", fontsize=9.5)
        ax.set_ylabel("Label Aktual", fontsize=9.5)
        batas = cm.max() * 0.55
        for r in range(4):
            for c in range(4):
                val = cm[r, c]
                teks = f"{val:.1f}" if val % 1 != 0 else f"{int(val)}"
                ax.text(
                    c, r, teks, ha="center", va="center",
                    color="white" if val > batas else "#1e293b",
                    fontsize=9.5, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Perbandingan Confusion Matrix (Rata-rata {N_RUNS} Run, 4-Fold Spatial CV)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "confusion_matrix_perbandingan.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Dot Plot Perbandingan Macro-F1 (Tanpa GLCM vs Dengan GLCM, Mean ± SD, legenda di luar plot)
    skenario = ["Spatial CV\n(Tanpa Aug)", "Spatial CV\n(Dgn Augmentasi)", "Uji LORO\nJatiluhur", "Uji LORO\nSaguling"]
    src_b = [
        ringkasan["cv_tanpa_aug_tanpa_glcm"],
        ringkasan["cv_tanpa_glcm"],
        ringkasan["loro_tanpa_glcm"]["Jatiluhur"],
        ringkasan["loro_tanpa_glcm"]["Saguling"],
    ]
    src_c = [
        ringkasan["cv_tanpa_aug_dengan_glcm"],
        ringkasan["cv_dengan_glcm"],
        ringkasan["loro_dengan_glcm"]["Jatiluhur"],
        ringkasan["loro_dengan_glcm"]["Saguling"],
    ]
    skor_b = [s["macro_f1"] for s in src_b]
    err_b = [s["macro_f1_std"] for s in src_b]
    skor_c = [s["macro_f1"] for s in src_c]
    err_c = [s["macro_f1_std"] for s in src_c]

    x = np.arange(len(skenario))
    dx = 0.14
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=180)
    ax.errorbar(
        x - dx, skor_b, yerr=err_b, fmt="o", markersize=8.5, capsize=5, elinewidth=1.6, capthick=1.4,
        color="#64748b", markeredgecolor="white", markeredgewidth=0.8,
        label="Tanpa GLCM (10 Fitur Spektral)",
    )
    ax.errorbar(
        x + dx, skor_c, yerr=err_c, fmt="s", markersize=8.5, capsize=5, elinewidth=1.6, capthick=1.4,
        color="#1e5fbe", markeredgecolor="white", markeredgewidth=0.8,
        label="Dengan GLCM + Tekstur (16 Fitur)",
    )
    for i in range(len(skenario)):
        ax.text(x[i] - dx, skor_b[i] + err_b[i] + 0.008, f"{skor_b[i]:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
        ax.text(x[i] + dx, skor_c[i] + err_c[i] + 0.008, f"{skor_c[i]:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax.set_xlim(-0.55, len(skenario) - 0.45)
    ax.set_ylim(0.84, 1.04)
    ax.set_ylabel("Macro F1-Score (Mean ± SD)", fontsize=10.5)
    ax.set_title(f"Perbandingan Macro-F1: Tanpa GLCM vs Dengan GLCM ({N_RUNS} Seed)", fontsize=12, fontweight="bold", pad=36)
    ax.set_xticks(x)
    ax.set_xticklabels(skenario, fontsize=9.8)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "perbandingan_glcm_vs_nonglcm.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Importance
    order = np.argsort(importances)
    names_sorted = [NAMA_FITUR_LENGKAP[i] for i in order]
    vals_sorted = importances[order] * 100.0
    colors_bar = ["#1e5fbe" if n in NAMA_FITUR_SPEKTRAL else "#2db446" for n in names_sorted]

    fig, ax = plt.subplots(figsize=(9.0, 6.2), dpi=160)
    ax.barh(names_sorted, vals_sorted, color=colors_bar)
    ax.set_xlim(0, float(max(vals_sorted)) * 1.16)
    ax.set_xlabel("Kontribusi Fitur (%)", fontsize=10)
    ax.set_title("Tingkat Kepentingan Fitur pada Model Random Forest Multi-Waduk", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for idx, v in enumerate(vals_sorted):
        ax.text(v + 0.25, idx, f"{v:.2f}%", va="center", fontsize=8.5)
    leg = [
        mpatches.Patch(color="#1e5fbe", label="Fitur Spektral & Indeks (10 fitur)"),
        mpatches.Patch(color="#2db446", label="Fitur Tekstur GLCM & Lokal B8 (6 fitur)"),
    ]
    ax.legend(handles=leg, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Perbandingan Baseline Classifier (Mean ± SD, 10 Run)
    clf_data = ringkasan["perbandingan_classifier"]
    nama_clf = list(clf_data.keys())
    oa_cv = [clf_data[k]["spatial_cv"]["overall_accuracy"] for k in nama_clf]
    oa_sd = [clf_data[k]["spatial_cv"]["overall_accuracy_std"] for k in nama_clf]
    f1_cv = [clf_data[k]["spatial_cv"]["macro_f1"] for k in nama_clf]
    f1_sd = [clf_data[k]["spatial_cv"]["macro_f1_std"] for k in nama_clf]
    f1_sg = [clf_data[k]["loro_saguling"]["macro_f1"] for k in nama_clf]
    sg_sd = [clf_data[k]["loro_saguling"]["macro_f1_std"] for k in nama_clf]

    x_c = np.arange(len(nama_clf))
    wc = 0.26
    fig, ax = plt.subplots(figsize=(10.8, 5.4), dpi=160)
    b_oa = ax.bar(x_c - wc, oa_cv, wc, yerr=oa_sd, capsize=3, label="Overall Accuracy (Spatial CV)", color="#1e5fbe", error_kw={"lw": 1.0})
    b_f1 = ax.bar(x_c, f1_cv, wc, yerr=f1_sd, capsize=3, label="Macro-F1 (Spatial CV)", color="#2db446", error_kw={"lw": 1.0})
    b_sg = ax.bar(x_c + wc, f1_sg, wc, yerr=sg_sd, capsize=3, label="Macro-F1 (LORO Saguling)", color="#be8c3c", error_kw={"lw": 1.0})
    ax.set_ylim(0.75, 1.05)
    ax.set_ylabel("Skor Performansi (Mean ± SD)", fontsize=10)
    ax.set_title(f"Perbandingan Random Forest terhadap Baseline Classifier ({N_RUNS} Run)", fontsize=12, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(nama_clf, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    for bars, errs in ((b_oa, oa_sd), (b_f1, f1_sd), (b_sg, sg_sd)):
        for bar, sd in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "perbandingan_baseline_classifier.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Sensitivitas Parameter GLCM (Mean ± SD, 10 Run)
    sp = ringkasan["studi_parameter_glcm"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=160)

    w_keys = list(sp["ukuran_jendela"].keys())
    w_oa = [sp["ukuran_jendela"][k]["overall_accuracy"] for k in w_keys]
    w_oa_s = [sp["ukuran_jendela"][k]["overall_accuracy_std"] for k in w_keys]
    w_f1 = [sp["ukuran_jendela"][k]["macro_f1"] for k in w_keys]
    w_f1_s = [sp["ukuran_jendela"][k]["macro_f1_std"] for k in w_keys]
    xw = np.arange(len(w_keys))
    axes[0].bar(xw - 0.17, w_oa, 0.34, yerr=w_oa_s, capsize=3.5, label="Overall Accuracy", color="#1e5fbe")
    axes[0].bar(xw + 0.17, w_f1, 0.34, yerr=w_f1_s, capsize=3.5, label="Macro-F1", color="#2db446")
    axes[0].set_ylim(0.84, 1.00)
    axes[0].set_xticks(xw)
    axes[0].set_xticklabels(w_keys, fontsize=9.5)
    axes[0].set_xlabel("Ukuran Jendela GLCM (1 piksel = 10 m)", fontsize=9.5)
    axes[0].set_ylabel("Skor Mean ± SD (4-Fold Spatial CV)", fontsize=9.5)
    axes[0].set_title("Pengaruh Ukuran Jendela GLCM (Level = 16)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for i, (vo, so, vf, sf) in enumerate(zip(w_oa, w_oa_s, w_f1, w_f1_s)):
        axes[0].text(i - 0.17, vo + so + 0.004, f"{vo:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[0].text(i + 0.17, vf + sf + 0.004, f"{vf:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    l_keys = list(sp["level_kuantisasi"].keys())
    l_oa = [sp["level_kuantisasi"][k]["overall_accuracy"] for k in l_keys]
    l_oa_s = [sp["level_kuantisasi"][k]["overall_accuracy_std"] for k in l_keys]
    l_f1 = [sp["level_kuantisasi"][k]["macro_f1"] for k in l_keys]
    l_f1_s = [sp["level_kuantisasi"][k]["macro_f1_std"] for k in l_keys]
    xl = np.arange(len(l_keys))
    axes[1].bar(xl - 0.17, l_oa, 0.34, yerr=l_oa_s, capsize=3.5, label="Overall Accuracy", color="#1e5fbe")
    axes[1].bar(xl + 0.17, l_f1, 0.34, yerr=l_f1_s, capsize=3.5, label="Macro-F1", color="#2db446")
    axes[1].set_ylim(0.84, 1.00)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(l_keys, fontsize=9.5)
    axes[1].set_xlabel("Jumlah Level Keabuan GLCM (Jendela = 5x5)", fontsize=9.5)
    axes[1].set_ylabel("Skor Mean ± SD (4-Fold Spatial CV)", fontsize=9.5)
    axes[1].set_title("Pengaruh Kuantisasi Level GLCM", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right", fontsize=8.5)
    for i, (vo, so, vf, sf) in enumerate(zip(l_oa, l_oa_s, l_f1, l_f1_s)):
        axes[1].text(i - 0.17, vo + so + 0.004, f"{vo:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[1].text(i + 0.17, vf + sf + 0.004, f"{vf:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle(f"Studi Sensitivitas Parameter Tekstur GLCM ({N_RUNS} Run)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "sensitivitas_parameter_glcm.png", bbox_inches="tight")
    plt.close(fig)


def jalankan_studi_parameter_glcm(arr7: np.ndarray, y7: np.ndarray, folds7: np.ndarray) -> dict:
    """Menguji variasi ukuran jendela (3x3, 5x5, 7x7) dan level kuantisasi (8, 16, 32) selama 10 run."""
    hasil_win = {}
    for win in (3, 5, 7):
        fold_feats = []
        t_ext = time.perf_counter()
        for f in range(4):
            tr = np.where(folds7 != f)[0]
            va = np.where(folds7 == f)[0]
            lo_f, hi_f = float(np.percentile(arr7[tr, 3, 3, 3], 1)), float(np.percentile(arr7[tr, 3, 3, 3], 99))
            x_tr = ekstrak_batch_fitur(arr7[tr], lo_f, hi_f, levels=16, window=win)
            x_va = ekstrak_batch_fitur(arr7[va], lo_f, hi_f, levels=16, window=win)
            fold_feats.append((tr, va, x_tr, x_va))
        dur_ext = time.perf_counter() - t_ext

        runs, durs = [], []
        for seed in SEEDS:
            t0 = time.perf_counter()
            oof = np.full(len(y7), 99, dtype=int)
            for tr, va, x_tr, x_va in fold_feats:
                clf = RandomForestClassifier(
                    n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1
                ).fit(x_tr, y7[tr])
                oof[va] = clf.predict(x_va)
            durs.append(dur_ext + (time.perf_counter() - t0))
            runs.append(hitung_metrik_4kelas(y7, oof))
        agg = agregasi_multi_run(runs)
        agg["waktu_rata_detik"] = round(float(np.mean(durs)), 3)
        hasil_win[f"{win}x{win}"] = agg

    hasil_lvl = {}
    for lvl in (8, 16, 32):
        fold_feats = []
        t_ext = time.perf_counter()
        for f in range(4):
            tr = np.where(folds7 != f)[0]
            va = np.where(folds7 == f)[0]
            lo_f, hi_f = float(np.percentile(arr7[tr, 3, 3, 3], 1)), float(np.percentile(arr7[tr, 3, 3, 3], 99))
            x_tr = ekstrak_batch_fitur(arr7[tr], lo_f, hi_f, levels=lvl, window=5)
            x_va = ekstrak_batch_fitur(arr7[va], lo_f, hi_f, levels=lvl, window=5)
            fold_feats.append((tr, va, x_tr, x_va))
        dur_ext = time.perf_counter() - t_ext

        runs, durs = [], []
        for seed in SEEDS:
            t0 = time.perf_counter()
            oof = np.full(len(y7), 99, dtype=int)
            for tr, va, x_tr, x_va in fold_feats:
                clf = RandomForestClassifier(
                    n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1
                ).fit(x_tr, y7[tr])
                oof[va] = clf.predict(x_va)
            durs.append(dur_ext + (time.perf_counter() - t0))
            runs.append(hitung_metrik_4kelas(y7, oof))
        agg = agregasi_multi_run(runs)
        agg["waktu_rata_detik"] = round(float(np.mean(durs)), 3)
        hasil_lvl[f"{lvl} level"] = agg

    return {
        "n_runs": N_RUNS,
        "jumlah_sampel_identik": int(len(y7)),
        "ukuran_jendela": hasil_win,
        "level_kuantisasi": hasil_lvl,
    }


def main() -> None:
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    patches_sr, y_list, group_list, waduk_list = [], [], [], []
    patches7_sr, y7_list, g7_list = [], [], []
    gid = 0

    print("1. Membaca citra Sentinel-2 & sampel anotasi GeoJSON dari 4 pengamatan...", flush=True)
    for prefix, nama_waduk, tanggal in DAFTAR_CITRA:
        tif_path = CITRA_DIR / f"{prefix}_multiband.tif"
        geo_path = SAMPEL_DIR / f"{prefix}_sampel.geojson"
        sr, scl, profile, _, _ = baca_citra_sentinel2(tif_path)
        mask_q = buat_mask_kualitas(sr, scl)
        geo = json.loads(geo_path.read_text(encoding="utf-8"))

        plot_peta_sampel_waduk(prefix, nama_waduk, tanggal, sr, mask_q, profile, geo["features"])

        b3, b11 = sr[..., 1], sr[..., 4]
        mndwi = np.where(np.abs(b3 + b11) > 1e-6, (b3 - b11) / (b3 + b11), np.nan)

        for feat in geo["features"]:
            props = feat["properties"]
            cid = int(props["class_id"])
            sid = str(props["sample_id"])
            geom_utm = transform_geom("EPSG:4326", profile["crs"], feat["geometry"])
            mask_poly = rasterize(
                [(geom_utm, 1)],
                out_shape=(profile["height"], profile["width"]),
                transform=profile["transform"],
                dtype="uint8",
            ).astype(bool)
            if sid == "M09":
                mask_poly &= mndwi < 0.45

            gid += 1
            rs, cs = np.where(mask_poly)
            for r, c in zip(rs, cs):
                if r < 2 or c < 2 or r + 3 > sr.shape[0] or c + 3 > sr.shape[1]:
                    continue
                if np.all(mask_q[r - 2 : r + 3, c - 2 : c + 3]):
                    patches_sr.append(sr[r - 2 : r + 3, c - 2 : c + 3])
                    y_list.append(cid)
                    group_list.append(gid)
                    waduk_list.append(nama_waduk)
                if r >= 3 and c >= 3 and r + 4 <= sr.shape[0] and c + 4 <= sr.shape[1]:
                    if np.all(mask_q[r - 3 : r + 4, c - 3 : c + 4]):
                        patches7_sr.append(sr[r - 3 : r + 4, c - 3 : c + 4])
                        y7_list.append(cid)
                        g7_list.append(gid)

    arr5 = np.asarray(patches_sr, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int32)
    g_arr = np.asarray(group_list, dtype=np.int32)
    w_arr = np.asarray(waduk_list)
    arr7 = np.asarray(patches7_sr, dtype=np.float64)
    y7_arr = np.asarray(y7_list, dtype=np.int32)
    g7_arr = np.asarray(g7_list, dtype=np.int32)
    print(f"   Total sampel valid: {len(y_arr)} piksel dari {gid} poligon ({dict(zip(*np.unique(y_arr, return_counts=True)))})", flush=True)

    folds = np.zeros(len(y_arr), dtype=int)
    folds7 = np.zeros(len(y7_arr), dtype=int)
    for cls in range(4):
        g_cls = sorted(np.unique(g_arr[y_arr == cls]), key=lambda g: -int((g_arr == g).sum()))
        for i, g in enumerate(g_cls):
            folds[g_arr == g] = i % 4
            folds7[g7_arr == g] = i % 4

    # Pra-hitung fitur mentah per fold (deterministik)
    cv_raw_folds = []
    for f in range(4):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        lo_f, hi_f = float(np.percentile(arr5[tr, 2, 2, 3], 1)), float(np.percentile(arr5[tr, 2, 2, 3], 99))
        x_tr_raw = ekstrak_batch_fitur(arr5[tr], lo_f, hi_f, levels=16, window=5)
        x_va = ekstrak_batch_fitur(arr5[va], lo_f, hi_f, levels=16, window=5)
        cv_raw_folds.append((tr, va, lo_f, hi_f, x_tr_raw, x_va))

    print(f"2. Evaluasi {N_RUNS}-Run 4-Fold Spatial CV (Tanpa GLCM vs Dengan GLCM, Tanpa & Dgn Augmentasi)...", flush=True)
    runs_raw_b, runs_raw_c, runs_aug_b, runs_aug_c = [], [], [], []
    # Simpan data augmentasi tiap run agar perbandingan 5 classifier memakai data latih yang 100% identik per run
    cv_aug_per_run = []
    for run_idx, seed in enumerate(SEEDS):
        oof_rb = np.full(len(y_arr), 99, dtype=int)
        oof_rc = np.full(len(y_arr), 99, dtype=int)
        oof_ab = np.full(len(y_arr), 99, dtype=int)
        oof_ac = np.full(len(y_arr), 99, dtype=int)
        fold_aug_list = []

        for f, (tr, va, lo_f, hi_f, x_tr_raw, x_va) in enumerate(cv_raw_folds):
            rf_rb = buat_classifier("Random Forest", seed).fit(x_tr_raw[:, :10], y_arr[tr])
            rf_rc = buat_classifier("Random Forest", seed).fit(x_tr_raw, y_arr[tr])
            oof_rb[va] = rf_rb.predict(x_va[:, :10])
            oof_rc[va] = rf_rc.predict(x_va)

            x_tr_aug, y_tr_aug = augmentasi_batch_latih(arr5[tr], y_arr[tr], lo_f, hi_f, seed=seed * 10 + f)
            fold_aug_list.append((va, x_tr_aug, y_tr_aug, x_va))
            rf_ab = buat_classifier("Random Forest", seed).fit(x_tr_aug[:, :10], y_tr_aug)
            rf_ac = buat_classifier("Random Forest", seed).fit(x_tr_aug, y_tr_aug)
            oof_ab[va] = rf_ab.predict(x_va[:, :10])
            oof_ac[va] = rf_ac.predict(x_va)

        cv_aug_per_run.append(fold_aug_list)
        runs_raw_b.append(hitung_metrik_4kelas(y_arr, oof_rb))
        runs_raw_c.append(hitung_metrik_4kelas(y_arr, oof_rc))
        runs_aug_b.append(hitung_metrik_4kelas(y_arr, oof_ab))
        runs_aug_c.append(hitung_metrik_4kelas(y_arr, oof_ac))

    print(f"3. Evaluasi {N_RUNS}-Run Lintas Waduk (Leave-One-Reservoir-Out: Saguling & Jatiluhur)...", flush=True)
    loro_runs_b = {"Saguling": [], "Jatiluhur": []}
    loro_runs_c = {"Saguling": [], "Jatiluhur": []}
    loro_aug_per_run = {"Saguling": [], "Jatiluhur": []}

    for target in ("Saguling", "Jatiluhur"):
        tr = np.where(w_arr != target)[0]
        va = np.where(w_arr == target)[0]
        lo_l, hi_l = float(np.percentile(arr5[tr, 2, 2, 3], 1)), float(np.percentile(arr5[tr, 2, 2, 3], 99))
        x_va = ekstrak_batch_fitur(arr5[va], lo_l, hi_l, levels=16, window=5)
        for seed in SEEDS:
            x_tr_a, y_tr_a = augmentasi_batch_latih(arr5[tr], y_arr[tr], lo_l, hi_l, seed=seed * 10 + 7)
            loro_aug_per_run[target].append((va, x_tr_a, y_tr_a, x_va))
            rf_lb = buat_classifier("Random Forest", seed).fit(x_tr_a[:, :10], y_tr_a)
            rf_lc = buat_classifier("Random Forest", seed).fit(x_tr_a, y_tr_a)
            loro_runs_b[target].append(hitung_metrik_4kelas(y_arr[va], rf_lb.predict(x_va[:, :10])))
            loro_runs_c[target].append(hitung_metrik_4kelas(y_arr[va], rf_lc.predict(x_va)))

    print(f"4. Perbandingan {N_RUNS}-Run Baseline Classifier (RF vs SVM vs MLP vs CART vs k-NN)...", flush=True)
    daftar_nama_clf = ["Random Forest", "SVM (RBF)", "MLP", "Decision Tree (CART)", "k-NN (k=5)"]
    hasil_clf = {}
    for nama_clf in daftar_nama_clf:
        cv_runs, sag_runs, jat_runs = [], [], []
        t_latih_list, t_pred_list = [], []
        for run_idx, seed in enumerate(SEEDS):
            oof_m = np.full(len(y_arr), 99, dtype=int)
            tl, tp = 0.0, 0.0
            for va, x_tr_aug, y_tr_aug, x_va in cv_aug_per_run[run_idx]:
                mdl = buat_classifier(nama_clf, seed)
                t0 = time.perf_counter()
                mdl.fit(x_tr_aug, y_tr_aug)
                tl += time.perf_counter() - t0
                t1 = time.perf_counter()
                oof_m[va] = mdl.predict(x_va)
                tp += time.perf_counter() - t1
            cv_runs.append(hitung_metrik_4kelas(y_arr, oof_m))
            t_latih_list.append(tl)
            t_pred_list.append(tp * 1000.0)

            for target, bucket in (("Saguling", sag_runs), ("Jatiluhur", jat_runs)):
                va, x_tr_a, y_tr_a, x_va = loro_aug_per_run[target][run_idx]
                mdl_l = buat_classifier(nama_clf, seed)
                mdl_l.fit(x_tr_a, y_tr_a)
                bucket.append(hitung_metrik_4kelas(y_arr[va], mdl_l.predict(x_va)))

        hasil_clf[nama_clf] = {
            "spatial_cv": agregasi_multi_run(cv_runs),
            "loro_saguling": agregasi_multi_run(sag_runs),
            "loro_jatiluhur": agregasi_multi_run(jat_runs),
            "waktu_latih_4fold_mean_s": round(float(np.mean(t_latih_list)), 3),
            "waktu_latih_4fold_std_s": round(float(np.std(t_latih_list, ddof=1)), 3),
            "waktu_prediksi_4fold_mean_ms": round(float(np.mean(t_pred_list)), 2),
            "waktu_prediksi_4fold_std_ms": round(float(np.std(t_pred_list, ddof=1)), 2),
        }
        scv = hasil_clf[nama_clf]["spatial_cv"]
        print(
            f"   - {nama_clf:22s}: OA={scv['overall_accuracy']:.4f}±{scv['overall_accuracy_std']:.4f} | "
            f"F1={scv['macro_f1']:.4f}±{scv['macro_f1_std']:.4f} | "
            f"Sag={hasil_clf[nama_clf]['loro_saguling']['macro_f1']:.4f}±{hasil_clf[nama_clf]['loro_saguling']['macro_f1_std']:.4f} | "
            f"Latih={hasil_clf[nama_clf]['waktu_latih_4fold_mean_s']}s",
            flush=True,
        )

    print(f"5. Studi {N_RUNS}-Run Sensitivitas Parameter GLCM...", flush=True)
    studi_glcm = jalankan_studi_parameter_glcm(arr7, y7_arr, folds7)

    # Uji signifikansi statistik berpasangan antar 10 run
    agg_raw_b = agregasi_multi_run(runs_raw_b)
    agg_raw_c = agregasi_multi_run(runs_raw_c)
    agg_aug_b = agregasi_multi_run(runs_aug_b)
    agg_aug_c = agregasi_multi_run(runs_aug_c)

    uji_stat = {
        "glcm_vs_nonglcm_tanpa_aug_macro_f1": uji_statistik_berpasangan(agg_raw_c["per_run_macro_f1"], agg_raw_b["per_run_macro_f1"]),
        "glcm_vs_nonglcm_tanpa_aug_oa": uji_statistik_berpasangan(agg_raw_c["per_run_oa"], agg_raw_b["per_run_oa"]),
        "glcm_vs_nonglcm_dgn_aug_macro_f1": uji_statistik_berpasangan(agg_aug_c["per_run_macro_f1"], agg_aug_b["per_run_macro_f1"]),
        "glcm_vs_nonglcm_dgn_aug_oa": uji_statistik_berpasangan(agg_aug_c["per_run_oa"], agg_aug_b["per_run_oa"]),
        "rf_vs_baseline_oa": {
            nm: uji_statistik_berpasangan(
                hasil_clf["Random Forest"]["spatial_cv"]["per_run_oa"],
                hasil_clf[nm]["spatial_cv"]["per_run_oa"],
            )
            for nm in daftar_nama_clf if nm != "Random Forest"
        },
        "rf_vs_baseline_macro_f1": {
            nm: uji_statistik_berpasangan(
                hasil_clf["Random Forest"]["spatial_cv"]["per_run_macro_f1"],
                hasil_clf[nm]["spatial_cv"]["per_run_macro_f1"],
            )
            for nm in daftar_nama_clf if nm != "Random Forest"
        },
    }

    print("6. Melatih model final dan menyimpan grafik evaluasi (Mean ± SD)...", flush=True)
    lo_all, hi_all = float(np.percentile(arr5[:, 2, 2, 3], 1)), float(np.percentile(arr5[:, 2, 2, 3], 99))
    x_full, y_full = augmentasi_batch_latih(arr5, y_arr, lo_all, hi_all, seed=42)
    rf_final = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(x_full, y_full)

    joblib.dump(
        {
            "model": rf_final,
            "glcm_range": (lo_all, hi_all),
            "feature_names": NAMA_FITUR_LENGKAP,
            "train_p01": np.nanpercentile(x_full, 1, axis=0),
            "train_p99": np.nanpercentile(x_full, 99, axis=0),
        },
        OUT_MODEL / "model_deteksi_waduk.joblib",
    )

    ringkasan = {
        "n_runs": N_RUNS,
        "seeds": SEEDS,
        "total_piksel_asli": int(len(y_arr)),
        "total_piksel_latih_teraugmentasi": int(len(y_full)),
        "sebaran_kelas_asli": {NAMA_KELAS[k]: int((y_arr == k).sum()) for k in range(4)},
        "cv_tanpa_aug_tanpa_glcm": agg_raw_b,
        "cv_tanpa_aug_dengan_glcm": agg_raw_c,
        "cv_tanpa_glcm": agg_aug_b,
        "cv_dengan_glcm": agg_aug_c,
        "loro_tanpa_glcm": {t: agregasi_multi_run(loro_runs_b[t]) for t in ("Saguling", "Jatiluhur")},
        "loro_dengan_glcm": {t: agregasi_multi_run(loro_runs_c[t]) for t in ("Saguling", "Jatiluhur")},
        "perbandingan_classifier": hasil_clf,
        "studi_parameter_glcm": studi_glcm,
        "uji_signifikansi_statistik": uji_stat,
        "feature_importances": {n: round(float(v), 4) for n, v in zip(NAMA_FITUR_LENGKAP, rf_final.feature_importances_)},
    }
    (OUT_MODEL / "ringkasan_evaluasi.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_hasil_evaluasi(ringkasan, rf_final.feature_importances_)

    print("Selesai! Evaluasi 10-run, uji statistik, model, dan grafik error bar tersimpan di hasil/.", flush=True)


if __name__ == "__main__":
    main()
