"""Pelatihan model Random Forest Multi-Waduk, evaluasi Tanpa GLCM vs Dengan GLCM,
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
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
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
    ekstrak_fitur_patch,
)

ROOT = Path(__file__).resolve().parents[1]
CITRA_DIR = ROOT / "dataset/citra_satelit"
SAMPEL_DIR = ROOT / "dataset/sampel_anotasi"
OUT_MODEL = ROOT / "hasil/model"
OUT_SAMPEL = ROOT / "hasil/visualisasi_sampel"
OUT_EVAL = ROOT / "hasil/evaluasi"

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
        "overall_accuracy": round(oa, 4),
        "kappa": round(kappa, 4),
        "macro_f1": round(macro_f1, 4),
        "precision_alga": round(p_alga, 4),
        "recall_alga": round(r_alga, 4),
        "f1_alga": round(f1_alga, 4),
        "bersih_ke_kja": f"{fp_bersih_kja}/{total_bersih}",
        "keruh_ke_alga": f"{fp_keruh_alga}/{total_keruh}",
        "keramba_ke_alga": f"{fp_kja_alga}/{total_kja}",
        "jumlah_sampel": int(len(y_true)),
    }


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

        # Gambar kotak penanda sedikit lebih besar agar lokasi sampel kecil mudah terlihat di peta utuh
        cx, cy = float(np.mean(xs_all)), float(np.mean(ys_all))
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

    legenda = [
        mpatches.Patch(color=WARNA_KELAS_HEX[c], label=f"{c}: {NAMA_KELAS[c]}")
        for c in (0, 1, 2, 3)
    ]
    ax.legend(handles=legenda, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    ax.set_xlabel("Kolom Piksel (1 piksel = 10 m)", fontsize=9)
    ax.set_ylabel("Baris Piksel (1 piksel = 10 m)", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_SAMPEL / f"sampel_{prefix}.png", bbox_inches="tight")
    plt.close(fig)


def augmentasi_patch_latih(
    patches_sr: List[np.ndarray],
    patches_ok: List[np.ndarray],
    labels: np.ndarray,
    lo: float,
    hi: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Augmentasi fisik data latih: rotasi/flip 5x5 + simulasi variasi kabut tipis & iluminasi."""
    rng = np.random.default_rng(seed)
    x_list, y_list = [], []

    for sr_p, ok_p, y in zip(patches_sr, patches_ok, labels):
        v0, valid0 = ekstrak_fitur_patch(sr_p, ok_p, lo, hi)
        if valid0:
            x_list.append(v0)
            y_list.append(int(y))

        n_aug = 3 if y in (1, 3) else 1
        for _ in range(n_aug):
            k_rot = int(rng.integers(0, 4))
            p_aug = np.rot90(sr_p, k=k_rot, axes=(0, 1))
            ok_aug = np.rot90(ok_p, k=k_rot, axes=(0, 1))
            if bool(rng.integers(0, 2)):
                p_aug = np.fliplr(p_aug)
                ok_aug = np.fliplr(ok_aug)

            haze = float(rng.uniform(-0.008, 0.032))
            scale = float(rng.uniform(0.92, 1.08))
            p_jit = p_aug.copy() * scale
            for idx_b, faktor in enumerate([1.0, 0.90, 0.75, 0.55, 0.25, 0.20]):
                p_jit[..., idx_b] += haze * faktor
            p_jit = np.clip(p_jit, 0.0001, 1.2)

            v_a, valid_a = ekstrak_fitur_patch(p_jit, ok_aug, lo, hi)
            if valid_a:
                x_list.append(v_a)
                y_list.append(int(y))

    return np.asarray(x_list, dtype=np.float64), np.asarray(y_list, dtype=np.int32)


def plot_hasil_evaluasi(ringkasan: dict, importances: np.ndarray) -> None:
    """Membuat 3 grafik evaluasi: Confusion Matrix, Bar Chart GLCM, dan Feature Importance."""
    OUT_EVAL.mkdir(parents=True, exist_ok=True)
    label_sumbu = [NAMA_KELAS[i] for i in range(4)]

    # 1. Confusion Matrix 4x4 berdampingan (Tanpa GLCM vs Dengan GLCM)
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
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}",
                    ha="center",
                    va="center",
                    color="white" if cm[r, c] > batas else "#1e293b",
                    fontsize=10,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Perbandingan Confusion Matrix (4-Fold Spatial Cross-Validation)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "confusion_matrix_perbandingan.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Grafik Batang Perbandingan Macro-F1 (Tanpa GLCM vs Dengan GLCM)
    skenario = [
        "Spatial CV\n(Tanpa Aug)",
        "Spatial CV\n(Dgn Augmentasi)",
        "Uji LORO\nJatiluhur",
        "Uji LORO\nSaguling",
    ]
    skor_b = [
        ringkasan["cv_tanpa_aug_tanpa_glcm"]["macro_f1"],
        ringkasan["cv_tanpa_glcm"]["macro_f1"],
        ringkasan["loro_tanpa_glcm"]["Jatiluhur"]["macro_f1"],
        ringkasan["loro_tanpa_glcm"]["Saguling"]["macro_f1"],
    ]
    skor_c = [
        ringkasan["cv_tanpa_aug_dengan_glcm"]["macro_f1"],
        ringkasan["cv_dengan_glcm"]["macro_f1"],
        ringkasan["loro_dengan_glcm"]["Jatiluhur"]["macro_f1"],
        ringkasan["loro_dengan_glcm"]["Saguling"]["macro_f1"],
    ]
    x = np.arange(len(skenario))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    b1 = ax.bar(x - w / 2, skor_b, w, label="Tanpa GLCM (10 Fitur Spektral)", color="#64748b")
    b2 = ax.bar(x + w / 2, skor_c, w, label="Dengan GLCM + Tekstur (16 Fitur)", color="#1e5fbe")
    ax.set_ylim(0.80, 1.04)
    ax.set_ylabel("Macro F1-Score (4 Kelas)", fontsize=10)
    ax.set_title("Pengaruh Fitur Tekstur GLCM terhadap Akurasi Klasifikasi Multi-Waduk", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(skenario, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_EVAL / "perbandingan_glcm_vs_nonglcm.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Importance (Membedakan warna Spektral vs GLCM/Tekstur)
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

    # 4. Perbandingan Baseline Classifier (RF vs SVM vs MLP vs CART vs k-NN)
    if "perbandingan_classifier" in ringkasan:
        clf_data = ringkasan["perbandingan_classifier"]
        nama_clf = list(clf_data.keys())
        oa_cv = [clf_data[k]["spatial_cv"]["overall_accuracy"] for k in nama_clf]
        f1_cv = [clf_data[k]["spatial_cv"]["macro_f1"] for k in nama_clf]
        f1_sag = [clf_data[k]["loro_saguling"]["macro_f1"] for k in nama_clf]

        x_c = np.arange(len(nama_clf))
        wc = 0.26
        fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
        b_oa = ax.bar(x_c - wc, oa_cv, wc, label="Overall Accuracy (Spatial CV)", color="#1e5fbe")
        b_f1 = ax.bar(x_c, f1_cv, wc, label="Macro-F1 (Spatial CV)", color="#2db446")
        b_sg = ax.bar(x_c + wc, f1_sag, wc, label="Macro-F1 (LORO Saguling)", color="#be8c3c")
        ax.set_ylim(0.70, 1.04)
        ax.set_ylabel("Skor Performansi", fontsize=10)
        ax.set_title("Perbandingan Performansi Random Forest terhadap Baseline Classifier", fontsize=12, fontweight="bold")
        ax.set_xticks(x_c)
        ax.set_xticklabels(nama_clf, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True)
        for bars in (b_oa, b_f1, b_sg):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUT_EVAL / "perbandingan_baseline_classifier.png", bbox_inches="tight")
        plt.close(fig)

    # 5. Sensitivitas Parameter GLCM (Ukuran Jendela & Level Kuantisasi)
    if "studi_parameter_glcm" in ringkasan:
        sp = ringkasan["studi_parameter_glcm"]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

        w_keys = list(sp["ukuran_jendela"].keys())
        w_f1 = [sp["ukuran_jendela"][k]["macro_f1"] for k in w_keys]
        w_oa = [sp["ukuran_jendela"][k]["overall_accuracy"] for k in w_keys]
        xw = np.arange(len(w_keys))
        axes[0].bar(xw - 0.17, w_oa, 0.34, label="Overall Accuracy", color="#1e5fbe")
        axes[0].bar(xw + 0.17, w_f1, 0.34, label="Macro-F1", color="#2db446")
        axes[0].set_ylim(0.84, 1.00)
        axes[0].set_xticks(xw)
        axes[0].set_xticklabels(w_keys, fontsize=9.5)
        axes[0].set_xlabel("Ukuran Jendela GLCM (1 piksel = 10 m)", fontsize=9.5)
        axes[0].set_ylabel("Skor (4-Fold Spatial CV)", fontsize=9.5)
        axes[0].set_title("Pengaruh Ukuran Jendela GLCM (Level = 16)", fontsize=10.5, fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        axes[0].legend(loc="lower right", fontsize=8.5)
        for i, (vo, vf) in enumerate(zip(w_oa, w_f1)):
            axes[0].text(i - 0.17, vo + 0.004, f"{vo:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            axes[0].text(i + 0.17, vf + 0.004, f"{vf:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        l_keys = list(sp["level_kuantisasi"].keys())
        l_f1 = [sp["level_kuantisasi"][k]["macro_f1"] for k in l_keys]
        l_oa = [sp["level_kuantisasi"][k]["overall_accuracy"] for k in l_keys]
        xl = np.arange(len(l_keys))
        axes[1].bar(xl - 0.17, l_oa, 0.34, label="Overall Accuracy", color="#1e5fbe")
        axes[1].bar(xl + 0.17, l_f1, 0.34, label="Macro-F1", color="#2db446")
        axes[1].set_ylim(0.84, 1.00)
        axes[1].set_xticks(xl)
        axes[1].set_xticklabels(l_keys, fontsize=9.5)
        axes[1].set_xlabel("Jumlah Level Keabuan GLCM (Jendela = 5x5)", fontsize=9.5)
        axes[1].set_ylabel("Skor (4-Fold Spatial CV)", fontsize=9.5)
        axes[1].set_title("Pengaruh Kuantisasi Level GLCM", fontsize=10.5, fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        axes[1].legend(loc="lower right", fontsize=8.5)
        for i, (vo, vf) in enumerate(zip(l_oa, l_f1)):
            axes[1].text(i - 0.17, vo + 0.004, f"{vo:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            axes[1].text(i + 0.17, vf + 0.004, f"{vf:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        fig.suptitle("Studi Sensitivitas Parameter Tekstur GLCM", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUT_EVAL / "sensitivitas_parameter_glcm.png", bbox_inches="tight")
        plt.close(fig)


def buat_daftar_classifier() -> Dict[str, object]:
    """Mengembalikan kamus model usulan (RF) dan 4 baseline classifier dari literatur."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42)
        ),
        "MLP": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42)
        ),
        "Decision Tree (CART)": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "k-NN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")
        ),
    }


def ekstrak_batch_glcm_dan_spektral(
    patches_arr: np.ndarray,
    lo: float,
    hi: float,
    levels: int = 16,
    window: int = 5,
) -> np.ndarray:
    """Ekstraksi batch 16 fitur (10 spektral + 6 tekstur) pada array patch (N, 7, 7, 6) secara vektorisasi."""
    pad = (7 - window) // 2
    sub = patches_arr[:, pad : 7 - pad, pad : 7 - pad, :]
    c = window // 2
    b2, b3, b4, b8, b11 = sub[:, c, c, 0], sub[:, c, c, 1], sub[:, c, c, 2], sub[:, c, c, 3], sub[:, c, c, 4]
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


def jalankan_studi_parameter_glcm(
    patches7_sr: List[np.ndarray],
    patches7_ok: List[np.ndarray],
    y7: np.ndarray,
    folds7: np.ndarray,
) -> dict:
    """Menguji variasi ukuran jendela (3x3, 5x5, 7x7) dan level kuantisasi (8, 16, 32) secara adil pada sampel identik."""
    arr7 = np.asarray(patches7_sr, dtype=np.float64)
    hasil_win = {}
    for win in (3, 5, 7):
        t0 = time.perf_counter()
        oof = np.full(len(y7), 99, dtype=int)
        for f in range(4):
            tr = np.where(folds7 != f)[0]
            va = np.where(folds7 == f)[0]
            b8_tr = arr7[tr, 3, 3, 3]
            lo_f, hi_f = float(np.percentile(b8_tr, 1)), float(np.percentile(b8_tr, 99))
            x_tr = ekstrak_batch_glcm_dan_spektral(arr7[tr], lo_f, hi_f, levels=16, window=win)
            x_va = ekstrak_batch_glcm_dan_spektral(arr7[va], lo_f, hi_f, levels=16, window=win)
            clf = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr, y7[tr])
            oof[va] = clf.predict(x_va)
        dur = round(time.perf_counter() - t0, 3)
        met = hitung_metrik_4kelas(y7, oof)
        met["waktu_komputasi_detik"] = dur
        hasil_win[f"{win}x{win}"] = met

    hasil_lvl = {}
    for lvl in (8, 16, 32):
        t0 = time.perf_counter()
        oof = np.full(len(y7), 99, dtype=int)
        for f in range(4):
            tr = np.where(folds7 != f)[0]
            va = np.where(folds7 == f)[0]
            b8_tr = arr7[tr, 3, 3, 3]
            lo_f, hi_f = float(np.percentile(b8_tr, 1)), float(np.percentile(b8_tr, 99))
            x_tr = ekstrak_batch_glcm_dan_spektral(arr7[tr], lo_f, hi_f, levels=lvl, window=5)
            x_va = ekstrak_batch_glcm_dan_spektral(arr7[va], lo_f, hi_f, levels=lvl, window=5)
            clf = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr, y7[tr])
            oof[va] = clf.predict(x_va)
        dur = round(time.perf_counter() - t0, 3)
        met = hitung_metrik_4kelas(y7, oof)
        met["waktu_komputasi_detik"] = dur
        hasil_lvl[f"{lvl} level"] = met

    return {
        "jumlah_sampel_identik": int(len(y7)),
        "ukuran_jendela": hasil_win,
        "level_kuantisasi": hasil_lvl,
    }


def main() -> None:
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    patches_sr, patches_ok, y_list, group_list, waduk_list = [], [], [], [], []
    patches7_sr, patches7_ok, y7_list, g7_list = [], [], [], []
    gid = 0

    print("1. Membaca citra Sentinel-2 & sampel anotasi GeoJSON dari 4 pengamatan...")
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
            # Pada area keramba campuran M09, saring piksel air terbuka murni di sela rakit
            if sid == "M09":
                mask_poly &= mndwi < 0.45

            gid += 1
            rs, cs = np.where(mask_poly)
            for r, c in zip(rs, cs):
                if r < 2 or c < 2 or r + 3 > sr.shape[0] or c + 3 > sr.shape[1]:
                    continue
                ok_p = mask_q[r - 2 : r + 3, c - 2 : c + 3]
                if np.all(ok_p):
                    patches_sr.append(sr[r - 2 : r + 3, c - 2 : c + 3])
                    patches_ok.append(ok_p)
                    y_list.append(cid)
                    group_list.append(gid)
                    waduk_list.append(nama_waduk)
                if r >= 3 and c >= 3 and r + 4 <= sr.shape[0] and c + 4 <= sr.shape[1]:
                    ok_p7 = mask_q[r - 3 : r + 4, c - 3 : c + 4]
                    if np.all(ok_p7):
                        patches7_sr.append(sr[r - 3 : r + 4, c - 3 : c + 4])
                        patches7_ok.append(ok_p7)
                        y7_list.append(cid)
                        g7_list.append(gid)

    y_arr = np.asarray(y_list, dtype=np.int32)
    g_arr = np.asarray(group_list, dtype=np.int32)
    w_arr = np.asarray(waduk_list)
    y7_arr = np.asarray(y7_list, dtype=np.int32)
    g7_arr = np.asarray(g7_list, dtype=np.int32)
    print(f"   Total sampel valid: {len(y_arr)} piksel dari {gid} poligon ({dict(zip(*np.unique(y_arr, return_counts=True)))})")

    # Pembagian 4-Fold berbasis poligon independen (anti data leakage spasial)
    folds = np.zeros(len(y_arr), dtype=int)
    folds7 = np.zeros(len(y7_arr), dtype=int)
    for cls in range(4):
        g_cls = sorted(np.unique(g_arr[y_arr == cls]), key=lambda g: -int((g_arr == g).sum()))
        for i, g in enumerate(g_cls):
            folds[g_arr == g] = i % 4
            folds7[g7_arr == g] = i % 4

    print("2. Evaluasi 4-Fold Spatial Cross-Validation (Tanpa GLCM vs Dengan GLCM)...")
    oof_raw_b = np.full(len(y_arr), 99, dtype=int)
    oof_raw_c = np.full(len(y_arr), 99, dtype=int)
    oof_aug_b = np.full(len(y_arr), 99, dtype=int)
    oof_aug_c = np.full(len(y_arr), 99, dtype=int)
    cv_cache_aug = []

    for f in range(4):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        b8_tr = np.array([patches_sr[i][2, 2, 3] for i in tr])
        lo_f, hi_f = float(np.percentile(b8_tr, 1)), float(np.percentile(b8_tr, 99))

        x_tr_raw = np.asarray([ekstrak_fitur_patch(patches_sr[i], patches_ok[i], lo_f, hi_f)[0] for i in tr])
        x_va = np.asarray([ekstrak_fitur_patch(patches_sr[i], patches_ok[i], lo_f, hi_f)[0] for i in va])

        rf_rb = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_raw[:, :10], y_arr[tr])
        rf_rc = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_raw, y_arr[tr])
        oof_raw_b[va] = rf_rb.predict(x_va[:, :10])
        oof_raw_c[va] = rf_rc.predict(x_va)

        x_tr_aug, y_tr_aug = augmentasi_patch_latih([patches_sr[i] for i in tr], [patches_ok[i] for i in tr], y_arr[tr], lo_f, hi_f, seed=42 + f)
        cv_cache_aug.append((va, x_tr_aug, y_tr_aug, x_va))
        rf_ab = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_aug[:, :10], y_tr_aug)
        rf_ac = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_aug, y_tr_aug)
        oof_aug_b[va] = rf_ab.predict(x_va[:, :10])
        oof_aug_c[va] = rf_ac.predict(x_va)

    print("3. Evaluasi Lintas Waduk (Leave-One-Reservoir-Out)...")
    loro_b, loro_c = {}, {}
    loro_cache = {}
    for target in ["Saguling", "Jatiluhur"]:
        tr = np.where(w_arr != target)[0]
        va = np.where(w_arr == target)[0]
        b8_tr = np.array([patches_sr[i][2, 2, 3] for i in tr])
        lo_l, hi_l = float(np.percentile(b8_tr, 1)), float(np.percentile(b8_tr, 99))
        x_tr_a, y_tr_a = augmentasi_patch_latih([patches_sr[i] for i in tr], [patches_ok[i] for i in tr], y_arr[tr], lo_l, hi_l, seed=100)
        x_va = np.asarray([ekstrak_fitur_patch(patches_sr[i], patches_ok[i], lo_l, hi_l)[0] for i in va])
        loro_cache[target] = (va, x_tr_a, y_tr_a, x_va)

        rf_lb = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_a[:, :10], y_tr_a)
        rf_lc = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_a, y_tr_a)
        loro_b[target] = hitung_metrik_4kelas(y_arr[va], rf_lb.predict(x_va[:, :10]))
        loro_c[target] = hitung_metrik_4kelas(y_arr[va], rf_lc.predict(x_va))

    print("4. Perbandingan Baseline Classifier (RF vs SVM vs MLP vs CART vs k-NN)...")
    hasil_clf = {}
    for nama_clf in buat_daftar_classifier().keys():
        oof_m = np.full(len(y_arr), 99, dtype=int)
        t_latih, t_pred = 0.0, 0.0
        for va, x_tr_aug, y_tr_aug, x_va in cv_cache_aug:
            mdl = buat_daftar_classifier()[nama_clf]
            t0 = time.perf_counter()
            mdl.fit(x_tr_aug, y_tr_aug)
            t_latih += time.perf_counter() - t0
            t1 = time.perf_counter()
            oof_m[va] = mdl.predict(x_va)
            t_pred += time.perf_counter() - t1

        met_loro = {}
        for target, (va, x_tr_a, y_tr_a, x_va) in loro_cache.items():
            mdl_l = buat_daftar_classifier()[nama_clf]
            mdl_l.fit(x_tr_a, y_tr_a)
            met_loro[target] = hitung_metrik_4kelas(y_arr[va], mdl_l.predict(x_va))

        hasil_clf[nama_clf] = {
            "spatial_cv": hitung_metrik_4kelas(y_arr, oof_m),
            "loro_saguling": met_loro["Saguling"],
            "loro_jatiluhur": met_loro["Jatiluhur"],
            "waktu_latih_4fold_detik": round(t_latih, 3),
            "waktu_prediksi_4fold_ms": round(t_pred * 1000.0, 2),
        }

    print("5. Studi Sensitivitas Parameter GLCM (Ukuran Jendela & Kuantisasi Level)...")
    studi_glcm = jalankan_studi_parameter_glcm(patches7_sr, patches7_ok, y7_arr, folds7)

    print("6. Melatih model final dan menyimpan hasil grafik matplotlib...")
    b8_all = np.array([p[2, 2, 3] for p in patches_sr])
    lo_all, hi_all = float(np.percentile(b8_all, 1)), float(np.percentile(b8_all, 99))
    x_full, y_full = augmentasi_patch_latih(patches_sr, patches_ok, y_arr, lo_all, hi_all, seed=42)
    rf_final = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_full, y_full)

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
        "total_piksel_asli": int(len(y_arr)),
        "total_piksel_latih_teraugmentasi": int(len(y_full)),
        "sebaran_kelas_asli": {NAMA_KELAS[k]: int((y_arr == k).sum()) for k in range(4)},
        "cv_tanpa_aug_tanpa_glcm": hitung_metrik_4kelas(y_arr, oof_raw_b),
        "cv_tanpa_aug_dengan_glcm": hitung_metrik_4kelas(y_arr, oof_raw_c),
        "cv_tanpa_glcm": hitung_metrik_4kelas(y_arr, oof_aug_b),
        "cv_dengan_glcm": hitung_metrik_4kelas(y_arr, oof_aug_c),
        "loro_tanpa_glcm": loro_b,
        "loro_dengan_glcm": loro_c,
        "perbandingan_classifier": hasil_clf,
        "studi_parameter_glcm": studi_glcm,
        "feature_importances": {n: round(float(v), 4) for n, v in zip(NAMA_FITUR_LENGKAP, rf_final.feature_importances_)},
    }
    (OUT_MODEL / "ringkasan_evaluasi.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_hasil_evaluasi(ringkasan, rf_final.feature_importances_)

    print(f"   CV Tanpa Aug : Tanpa GLCM={ringkasan['cv_tanpa_aug_tanpa_glcm']['macro_f1']} -> Dengan GLCM={ringkasan['cv_tanpa_aug_dengan_glcm']['macro_f1']}")
    print(f"   CV Dgn Aug   : Tanpa GLCM={ringkasan['cv_tanpa_glcm']['macro_f1']} -> Dengan GLCM={ringkasan['cv_dengan_glcm']['macro_f1']}")
    print(f"   LORO Jatiluhur: Tanpa GLCM={loro_b['Jatiluhur']['macro_f1']} -> Dengan GLCM={loro_c['Jatiluhur']['macro_f1']}")
    print(f"   LORO Saguling : Tanpa GLCM={loro_b['Saguling']['macro_f1']} -> Dengan GLCM={loro_c['Saguling']['macro_f1']}")
    print("   Perbandingan Classifier (Spatial CV Macro-F1 / OA / Waktu Latih):")
    for nm, v in hasil_clf.items():
        scv = v["spatial_cv"]
        print(f"     - {nm:22s}: OA={scv['overall_accuracy']:.4f} | Macro-F1={scv['macro_f1']:.4f} | Kappa={scv['kappa']:.4f} | Saguling={v['loro_saguling']['macro_f1']:.4f} | Latih={v['waktu_latih_4fold_detik']}s")
    print("   Studi Parameter GLCM:")
    for wk, wv in studi_glcm["ukuran_jendela"].items():
        print(f"     - Jendela {wk}: OA={wv['overall_accuracy']:.4f} | Macro-F1={wv['macro_f1']:.4f} | Kappa={wv['kappa']:.4f} | Bersih->KJA={wv['bersih_ke_kja']} | Waktu={wv['waktu_komputasi_detik']}s")
    for lk, lv in studi_glcm["level_kuantisasi"].items():
        print(f"     - {lk:10s}: OA={lv['overall_accuracy']:.4f} | Macro-F1={lv['macro_f1']:.4f} | Kappa={lv['kappa']:.4f} | Bersih->KJA={lv['bersih_ke_kja']} | Waktu={lv['waktu_komputasi_detik']}s")
    print("Selesai! Model, peta sampel, dan grafik evaluasi tersimpan di folder hasil/.")


if __name__ == "__main__":
    main()
