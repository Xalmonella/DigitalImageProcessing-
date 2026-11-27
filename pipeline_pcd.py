"""
===============================================================================
pipeline_pcd.py — Pipeline Eksperimen Tugas Besar Pengolahan Citra Digital (PCD)
Selaras dengan:
  - KONTEKS_PROYEK.md (5 November 2026)
  - PROTOKOL_TAHAP_1.md (Versi 2.8 — Skema 4 Kelas & Uji Gangguan)
  - SPESIFIKASI_TAHAP_2.md (Versi 1.9 — 8 Fitur B, GLCM B8, Mask 2 Mode)
===============================================================================
Target 4 Kelas Operasional:
  0 : Air bersih (air relatif jernih secara optik)
  1 : Air keruh (air terbuka tampak keruh)
  2 : Alga/gulma (tutupan terapung target utama deteksi)
  3 : Keramba (struktur KJA — kelas pembeda penekan alarm palsu alga/gulma)
  99: Tidak teramati / Ambigu (dikeluarkan dari penyebut metrik kelas)

Fitur Utama Skrip Ini:
1. Verifikasi Aritmetika Sintetis Tahap 2 Bagian 11 (5 uji wajib).
2. Konversi skala reflektansi permukaan (SR) yang membedakan aturan:
   - GEE COPERNICUS/S2_SR_HARMONIZED : rho = DN * 0.0001 (nodata = -9999)
   - AWS Earth Search L2A (STAC)     : mask DN == 0; offset mengikuti riwayat COG
3. Pembentukan Mask Dua Mode dari band SCL (Spesifikasi Bagian 9):
   - Mode Ketat            : kecualikan SCL 0,1,3,8,9,10,11 + buffer 20 m dari 3,8,9,10
   - Mode Diagnostik       : kecualikan SCL 0,1,8,9,11; simpan flag SCL 3, 10, & buffer
4. Perhitungan 8 Fitur Kandidat B (Spesifikasi Bagian 6 & 8):
   [B2_sr, B3_sr, B4_sr, B8_sr, B11_sr, B12_sr, NDVI_B8_B4, FAI_B8_B4_B11]
   dengan panjang gelombang nominal tetap FAI (665, 835, 1610 nm) dan penjaga
   penyebut rasio |denom| <= 1e-6 tanpa menambah epsilon ke nilai valid.
5. Ekstraksi Tekstur GLCM dari kanal B8 (10 m asli) untuk Konfigurasi C tanpa
   mengisi piksel nodata/mask dengan nol buatan.
6. Evaluasi 4 Kelas (B vs. C) dengan Regresi Logistik L2 + StandardScaler
   (fit hanya pada latih), melaporkan:
   - Precision, Recall, dan F1 Alga/gulma (kelas 2)
   - Proporsi Positif Palsu Air Keruh -> Alga/gulma (pembilang/penyebut)
   - Proporsi Positif Palsu Keramba -> Alga/gulma (pembilang/penyebut)
   - Confusion Matrix 4x4, Macro-F1 4 kelas, Cakupan Valid (%), serta
     Paired Block Bootstrap (2.000 pengulangan, seed tetap).
===============================================================================
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import rasterio
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# =============================================================================
# 1. DEFINISI KELAS, BAND, DAN KONSTANTA SPESIFIKASI TAHAP 2 v1.9
# =============================================================================
CLASS_NAMES = {
    0: "Air Bersih (Relatif Jernih)",
    1: "Air Keruh",
    2: "Alga/Gulma",
    3: "Keramba (KJA)",
}
UNOBSERVED_OR_AMBIGUOUS = 99
NODATA_VAL = -9999.0

# Enam band SR kandidat B/C sesuai Spesifikasi Tahap 2 Bagian 3 & 8
SR_BAND_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12"]
SR_IDX = {name: i for i, name in enumerate(SR_BAND_NAMES)}

# Panjang gelombang nominal tetap FAI (Spesifikasi Bagian 6): 665, 835, 1610 nm
FAI_K_NOMINAL = (835.0 - 665.0) / (1610.0 - 665.0)  # 170 / 945 = 0.17989417989417988
RATIO_DENOM_MIN = 1e-6


# =============================================================================
# 2. KONVERSI SKALA PENYEDIA DATA (GEE HARMONIZED VS EARTH SEARCH STAC)
# =============================================================================
def convert_dn_to_sr(
    raw_dn: np.ndarray,
    provider: str = "gee_harmonized",
    already_scaled: bool = False,
    boa_offset_applied: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mengonversi Digital Number (DN) ke Surface Reflectance (Float32/Float64)
    sesuai Spesifikasi Tahap 2 Bagian 4:
    - 'gee_harmonized'  : rho = DN * 0.0001 (nodata = -9999 atau NaN)
    - 'earth_search_l2a': nodata = 0 dimask terlebih dahulu. COG yang sudah
      dikurangi 1000 DN cukup dikali 0.0001. Nilai boa_offset_applied wajib
      didukung audit sumber karena metadata penyedia pernah tidak konsisten.
    Mengembalikan (sr_array, valid_band_mask).
    """
    arr = raw_dn.astype(np.float64)
    if already_scaled:
        valid = np.isfinite(arr) & (arr != NODATA_VAL)
        out = np.where(valid, arr, np.nan)
        return out, valid

    if provider == "gee_harmonized":
        valid = np.isfinite(arr) & (arr != NODATA_VAL)
        out = np.where(valid, arr * 0.0001, np.nan)
        return out, valid
    elif provider == "earth_search_l2a":
        if not isinstance(boa_offset_applied, (bool, np.bool_)):
            raise ValueError("Riwayat offset COG wajib dinyatakan berdasarkan audit sumber.")
        valid = np.isfinite(arr) & (arr > 0) & (arr < 65535)
        offset = 0.0 if boa_offset_applied else -0.1
        out = np.where(valid, arr * 0.0001 + offset, np.nan)
        return out, valid
    else:
        raise ValueError(f"Provider tidak dikenal: {provider}")


# =============================================================================
# 3. RUMUS INDEKS (NDVI & FAI) DAN ATURAN KONFIGURASI A (BAGIAN 6 & 7)
# =============================================================================
def compute_ndvi_and_fai(
    r4: np.ndarray, r8: np.ndarray, r11: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Menghitung NDVI_B8_B4 dan FAI_B8_B4_B11 sesuai Spesifikasi Tahap 2 Bagian 6:
    - Tidak menambahkan epsilon ke penyebut.
    - Jika |r8 + r4| <= 0.000001 atau input tidak finite -> NDVI = NaN (masked).
    - FAI menggunakan k = (835 - 665) / (1610 - 665) = 0.179894179894...
    Mengembalikan (ndvi, fai, n_invalid_ndvi_denom).
    """
    r4_f = r4.astype(np.float64)
    r8_f = r8.astype(np.float64)
    r11_f = r11.astype(np.float64)

    finite_48 = np.isfinite(r4_f) & np.isfinite(r8_f) & (r4_f != NODATA_VAL) & (r8_f != NODATA_VAL)
    denom = r8_f + r4_f
    valid_denom = finite_48 & (np.abs(denom) > RATIO_DENOM_MIN)
    n_masked_denom = int(np.sum(finite_48 & (np.abs(denom) <= RATIO_DENOM_MIN)))

    ndvi = np.full_like(r8_f, np.nan, dtype=np.float64)
    np.divide(r8_f - r4_f, denom, out=ndvi, where=valid_denom)

    finite_all = finite_48 & np.isfinite(r11_f) & (r11_f != NODATA_VAL)
    baseline = r4_f + (r11_f - r4_f) * FAI_K_NOMINAL
    fai = np.where(finite_all, r8_f - baseline, np.nan)

    return ndvi, fai, n_masked_denom


def evaluate_rule_a(
    ndvi: np.ndarray,
    fai: np.ndarray,
    q_index: Optional[np.ndarray] = None,
    variant: str = "A-Gambar",
) -> np.ndarray:
    """
    Aturan Konfigurasi A sesuai Spesifikasi Tahap 2 Bagian 7:
      A_Gambar = (q > 0) OR (NDVI > 0) OR (FAI > 0.003)
      A_Teks   = (q > 0) OR (NDVI > -0.1) OR (FAI > 0.003)
    BATAS WAJIB:
    - q_index TIDAK BOLEH ditebak pada citra nyata. Jika q_index is None,
      fungsi menolak menjalankan evaluasi klaim metode Pu dkk.
    - Jika salah satu dari (ndvi, fai, q_index) tidak valid (NaN), keluaran
      ditandai -1 (tidak valid), BUKAN otomatis dianggap air (0).
    """
    if q_index is None:
        raise RuntimeError(
            "Konfigurasi A belum dapat dijalankan pada citra nyata karena rumus/band "
            "indeks ketiga (q / NDWI_R-SWIR) belum terverifikasi dari sumber primer "
            "(Spesifikasi Tahap 2 Bagian 7)."
        )
    valid = np.isfinite(ndvi) & np.isfinite(fai) & np.isfinite(q_index)
    ndvi_thresh = 0.0 if variant == "A-Gambar" else -0.1

    pos = (q_index > 0.0) | (ndvi > ndvi_thresh) | (fai > 0.003)
    out = np.full(ndvi.shape, -1, dtype=np.int32)
    out[valid] = pos[valid].astype(np.int32)
    return out


def run_stage2_arithmetic_checks() -> None:
    """
    Menjalankan 5 pemeriksaan aritmetika sintetis wajib pada Spesifikasi Tahap 2
    Bagian 11 (Tabel baris 152-158).
    """
    print("=" * 78)
    print("VERIFIKASI ARITMETIKA SINTETIS — SPESIFIKASI TAHAP 2 BAGIAN 11")
    print("=" * 78)

    # Uji 1: Semua band 0.1 -> NDVI = 0 dan FAI = 0
    ndvi1, fai1, _ = compute_ndvi_and_fai(np.array([0.1]), np.array([0.1]), np.array([0.1]))
    assert np.isclose(ndvi1[0], 0.0) and np.isclose(fai1[0], 0.0)
    print(f"  [LULUS Uji 1] Semua band 0.1          -> NDVI = {ndvi1[0]:.6f}, FAI = {fai1[0]:.9f}")

    # Uji 2: r4 = 0.02, r8 = 0.30, r11 = 0.10 -> NDVI = 0.875, FAI ~ 0.265608466
    ndvi2, fai2, _ = compute_ndvi_and_fai(np.array([0.02]), np.array([0.30]), np.array([0.10]))
    assert np.isclose(ndvi2[0], 0.875) and np.isclose(fai2[0], 0.265608465608)
    print(f"  [LULUS Uji 2] r4=0.02, r8=0.30, r11=0.10 -> NDVI = {ndvi2[0]:.6f}, FAI = {fai2[0]:.9f}")

    # Uji 3: Band dikalikan 10000 -> NDVI sama, FAI menjadi 10000 kali
    ndvi3, fai3, _ = compute_ndvi_and_fai(np.array([200.0]), np.array([3000.0]), np.array([1000.0]))
    assert np.isclose(ndvi3[0], ndvi2[0]) and np.isclose(fai3[0], fai2[0] * 10000.0)
    print(f"  [LULUS Uji 3] Band x 10000            -> NDVI = {ndvi3[0]:.6f}, FAI = {fai3[0]:.4f} (10000x)")

    # Uji 4: r4 + r8 = 0 -> NDVI tidak valid (NaN)
    ndvi4, _, n_bad = compute_ndvi_and_fai(np.array([0.0]), np.array([0.0]), np.array([0.05]))
    assert np.isnan(ndvi4[0]) and n_bad == 1
    print(f"  [LULUS Uji 4] r4 + r8 = 0             -> NDVI tidak valid (NaN), piksel ter-mask = {n_bad}")

    # Uji 5: NDVI = 0 dan kedua aturan lain False (q = -0.2, FAI = 0.0) -> A-Gambar False (0), A-Teks True (1)
    a_img = evaluate_rule_a(np.array([0.0]), np.array([0.0]), q_index=np.array([-0.2]), variant="A-Gambar")
    a_txt = evaluate_rule_a(np.array([0.0]), np.array([0.0]), q_index=np.array([-0.2]), variant="A-Teks")
    assert a_img[0] == 0 and a_txt[0] == 1
    print(f"  [LULUS Uji 5] NDVI=0, q=-0.2, FAI=0   -> A-Gambar = {bool(a_img[0])}, A-Teks = {bool(a_txt[0])}\n")


# =============================================================================
# 4. MASK KUALITAS DUA MODE (KETAT VS DIAGNOSTIK — SPESIFIKASI BAGIAN 9)
# =============================================================================
def build_quality_masks(
    sr_6band: np.ndarray, scl_map: np.ndarray, buffer_pixels: int = 2
) -> Dict[str, np.ndarray]:
    """
    Membentuk mask kualitas pada grid 10 m (buffer 20 m = 2 piksel):
    - Mode Ketat: kecualikan SCL 0,1,3,8,9,10,11, nodata/band hilang, dan buffer
      20 m dari SCL 3,8,9,10.
    - Mode Diagnostik: kecualikan SCL 0,1,8,9,11 dan nodata/band hilang;
      pertahankan SCL 3 (bayangan awan), SCL 10 (cirrus), dan buffer sebagai flag.
    """
    if sr_6band.shape != (*scl_map.shape, 6):
        raise ValueError("Enam band optik dan SCL harus berada pada grid yang sama.")
    if not isinstance(buffer_pixels, int) or buffer_pixels < 0:
        raise ValueError("Radius buffer harus bilangan bulat nonnegatif.")
    # Cek semua 6 band SR valid (finite dan bukan NODATA_VAL)
    all_bands_valid = np.all(np.isfinite(sr_6band) & (sr_6band != NODATA_VAL), axis=-1)

    # Flag pemicu buffer 20 m: SCL 3 (Cloud shadow), 8 (Cloud med), 9 (Cloud high), 10 (Cirrus)
    trigger = np.isin(scl_map, [3, 8, 9, 10])

    # Dilasi maksimum sejauh buffer_pixels (2 piksel = 20 m)
    h, w = scl_map.shape
    pad = buffer_pixels
    trig_pad = np.pad(trigger, pad, mode="edge")
    buf_flag = np.zeros_like(trigger, dtype=bool)
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            if dx * dx + dy * dy <= pad * pad:
                buf_flag |= trig_pad[pad + dy : pad + dy + h, pad + dx : pad + dx + w]

    known_scl = np.isfinite(scl_map) & np.isin(scl_map, np.arange(12))
    invalid_strict_scl = ~known_scl | np.isin(scl_map, [0, 1, 3, 8, 9, 10, 11])
    valid_strict = all_bands_valid & (~invalid_strict_scl) & (~buf_flag)

    invalid_diag_scl = ~known_scl | np.isin(scl_map, [0, 1, 8, 9, 11])
    valid_diag = all_bands_valid & (~invalid_diag_scl)

    return {
        "valid_strict": valid_strict,
        "valid_diag": valid_diag,
        "flag_shadow_scl3": scl_map == 3,
        "flag_cirrus_scl10": scl_map == 10,
        "flag_buffer20m": buf_flag,
    }


# =============================================================================
# 5.PEMBENTUKAN 8 FITUR KONFIGURASI B & TEKSTUR GLCM B8 KONFIGURASI C
# =============================================================================
def compute_glcm_b8_no_nodata_fill(
    b8_sr: np.ndarray,
    valid_mask: np.ndarray,
    vmin_quant: float,
    vmax_quant: float,
    window_size: int = 5,
    levels: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menghitung fitur tekstur GLCM dari kanal B8 (10 m asli) sesuai Spesifikasi
    Tahap 2 Bagian 5, 8, dan 9:
    - Parameter kuantisasi (vmin_quant, vmax_quant) dipelajari HANYA dari sampel
      latih (mencegah data leakage).
    - Jendela lingkungan (window_size x window_size) yang memiliki SATU SAJA
      piksel tidak valid/nodata TIDAK DIISI dengan nol buatan, melainkan ditandai
      tidak valid (valid_glcm_center = False) agar cakupan dilaporkan jujur.
    """
    if b8_sr.ndim != 2 or valid_mask.shape != b8_sr.shape:
        raise ValueError("B8 dan mask harus berupa grid dua dimensi yang sama.")
    if not isinstance(window_size, int) or window_size < 3 or window_size % 2 == 0:
        raise ValueError("Jendela tekstur harus ganjil dan minimal 3.")
    if not isinstance(levels, int) or levels < 2:
        raise ValueError("Kuantisasi memerlukan minimal dua tingkat.")
    if not np.isfinite([vmin_quant, vmax_quant]).all() or vmax_quant <= vmin_quant:
        raise ValueError("Rentang kuantisasi harus finite dan meningkat.")
    valid_mask = valid_mask & np.isfinite(b8_sr) & (b8_sr != NODATA_VAL)
    h, w = b8_sr.shape
    pad = window_size // 2

    # Cek apakah seluruh piksel dalam jendela window_size x window_size valid
    mask_pad = np.pad(valid_mask, pad, mode="constant", constant_values=False)
    m_shape = (h, w, window_size, window_size)
    m_strides = mask_pad.strides + mask_pad.strides
    m_win = np.lib.stride_tricks.as_strided(mask_pad, shape=m_shape, strides=m_strides)
    valid_glcm_center = np.all(m_win, axis=(2, 3))

    # Kuantisasi B8 menggunakan rentang dari data latih
    denom_q = max(vmax_quant - vmin_quant, 1e-6)
    safe_b8 = np.where(valid_mask, b8_sr, vmin_quant)
    clipped = np.clip((safe_b8 - vmin_quant) / denom_q, 0.0, 1.0 - 1e-7)
    q = (clipped * levels).astype(np.int32)

    q_pad = np.pad(q, pad, mode="edge")
    q_strides = q_pad.strides + q_pad.strides
    windows = np.lib.stride_tricks.as_strided(q_pad, shape=m_shape, strides=q_strides)

    # Pasangan horizontal (dx=1, dy=0) dan vertikal (dx=0, dy=1), dirata-ratakan
    i_h, j_h = windows[:, :, :, :-1], windows[:, :, :, 1:]
    i_v, j_v = windows[:, :, :-1, :], windows[:, :, 1:, :]

    diff_h = (i_h - j_h).astype(np.float64)
    diff_v = (i_v - j_v).astype(np.float64)

    contrast = 0.5 * (np.mean(diff_h ** 2, axis=(2, 3)) + np.mean(diff_v ** 2, axis=(2, 3)))
    dissimilarity = 0.5 * (np.mean(np.abs(diff_h), axis=(2, 3)) + np.mean(np.abs(diff_v), axis=(2, 3)))
    homogeneity = 0.5 * (
        np.mean(1.0 / (1.0 + diff_h ** 2), axis=(2, 3))
        + np.mean(1.0 / (1.0 + diff_v ** 2), axis=(2, 3))
    )
    local_std = np.std(windows.astype(np.float64), axis=(2, 3))

    glcm_stack = np.stack([contrast, dissimilarity, homogeneity, local_std], axis=-1)
    glcm_stack[~valid_glcm_center] = np.nan
    return glcm_stack, valid_glcm_center


def extract_features_b(
    sr_6band: np.ndarray, mode_valid_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membentuk 8 fitur kandidat awal B sesuai Spesifikasi Tahap 2 Bagian 8:
      [B2_sr, B3_sr, B4_sr, B8_sr, B11_sr, B12_sr, NDVI_B8_B4, FAI_B8_B4_B11]
    Mengembalikan (X_B_8feat, valid_b_mask).
    """
    r4 = sr_6band[..., SR_IDX["B4"]]
    r8 = sr_6band[..., SR_IDX["B8"]]
    r11 = sr_6band[..., SR_IDX["B11"]]

    ndvi, fai, _ = compute_ndvi_and_fai(r4, r8, r11)
    x_b = np.concatenate([sr_6band, ndvi[..., None], fai[..., None]], axis=-1)
    valid_b = mode_valid_mask & np.all(np.isfinite(x_b), axis=-1)
    return x_b, valid_b


# =============================================================================
# 6. REGRESI LOGISTIK MULTIKELAS L2 (4 KELAS) DENGAN ANTI-DATA-LEAKAGE
# =============================================================================
class MultinomialLogisticL2:
    """
    Regresi Logistik Multikelas dengan regularisasi L2 dan StandardScaler yang
    mempelajari rata-rata serta simpangan baku HANYA dari data latih.
    """

    def __init__(self, l2_lambda: float = 1.0, lr: float = 0.2, max_iter: int = 600,
                 solver: str = "gradient"):
        self.l2_lambda = l2_lambda
        self.lr = lr
        self.max_iter = max_iter
        self.solver = solver
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int = 4) -> "MultinomialLogisticL2":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) == 0 or y.shape != (len(X),) or not np.isfinite(X).all():
            raise ValueError("Data latih harus tidak kosong, finite dan selaras dengan label.")
        if not np.array_equal(np.unique(y), np.arange(n_classes)):
            raise ValueError("Semua kelas harus tersedia di data latih; label 99 tidak dilatih.")
        if self.l2_lambda < 0 or self.lr <= 0 or self.max_iter < 1:
            raise ValueError("Parameter optimasi tidak valid.")
        self.mean_ = np.mean(X, axis=0, keepdims=True)
        self.std_ = np.std(X, axis=0, keepdims=True) + 1e-8
        Xs = (X - self.mean_) / self.std_

        n_samples, n_features = Xs.shape
        Y_oh = np.eye(n_classes)[y]

        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        weights = n_samples / (n_classes * np.maximum(counts, 1.0))
        sample_w = weights[y][:, None]

        self.W_ = np.zeros((n_features, n_classes), dtype=np.float64)
        self.b_ = np.zeros((1, n_classes), dtype=np.float64)

        if self.solver not in ("gradient", "newton"):
            raise ValueError("Solver harus gradient atau newton.")
        if self.solver == "newton":
            self._fit_newton(Xs, Y_oh, sample_w)
        for iteration in range(self.max_iter if self.solver == "gradient" else 0):
            logits = Xs @ self.W_ + self.b_
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_z = np.exp(logits)
            probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

            diff = (probs - Y_oh) * sample_w
            grad_W = (Xs.T @ diff) / n_samples + (self.l2_lambda / n_samples) * self.W_
            grad_b = np.mean(diff, axis=0, keepdims=True)
            self.W_ -= self.lr * grad_W
            self.b_ -= self.lr * grad_b
            self.n_iter_ = iteration + 1
        # Laporkan residu optimasi; jumlah iterasi tetap bukan bukti konvergensi.
        final_probs = self.predict_proba(X)
        final_diff = (final_probs - Y_oh) * sample_w
        final_grad_W = Xs.T @ final_diff / n_samples + self.l2_lambda / n_samples * self.W_
        final_grad_b = final_diff.mean(axis=0, keepdims=True)
        self.gradient_max_abs_ = float(max(np.abs(final_grad_W).max(), np.abs(final_grad_b).max()))
        self.converged_ = self.gradient_max_abs_ <= 1e-4
        return self

    def _fit_newton(self, xs, targets, sample_w):
        """Newton berperedam + Armijo untuk model kecil; L2 tidak mengenai bias."""
        x = np.column_stack([xs, np.ones(len(xs))])
        n, d = x.shape
        k = targets.shape[1]
        theta = np.zeros((d, k))
        reg = np.full((d, k), self.l2_lambda / n)
        reg[-1] = 0
        def objective(t):
            logits = x @ t
            logits -= logits.max(axis=1, keepdims=True)
            logs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            return float(-(sample_w * targets * logs).sum() / n + .5 * (reg * t ** 2).sum())
        self.loss_history_ = [objective(theta)]
        for iteration in range(self.max_iter):
            logits = x @ theta
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
            gradient = x.T @ ((p - targets) * sample_w) / n + reg * theta
            if np.abs(gradient).max() <= 1e-7:
                break
            covariance = -p[:, :, None] * p[:, None, :]
            covariance[:, np.arange(k), np.arange(k)] += p
            covariance *= sample_w[:, :, None]
            hessian = np.einsum("ni,nj,nab->iajb", x, x, covariance, optimize=True).reshape(d*k, d*k) / n
            diagonal = np.diag_indices(d*k)
            hessian[diagonal] += reg.ravel() + 1e-8
            direction = np.linalg.solve(hessian, gradient.ravel()).reshape(d,k)
            slope = float((gradient * direction).sum())
            step = 1.0
            current = self.loss_history_[-1]
            while step >= 1e-10:
                trial = theta - step * direction
                loss = objective(trial)
                if loss <= current - 1e-4 * step * slope:
                    theta = trial
                    self.loss_history_.append(loss)
                    break
                step *= .5
            else:
                raise RuntimeError("Optimasi Newton gagal menurunkan loss.")
        self.n_iter_ = iteration + 1
        self.W_, self.b_ = theta[:-1], theta[-1:]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W_ is None:
            raise ValueError("Model belum dilatih.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.W_.shape[0] or not np.isfinite(X).all():
            raise ValueError("Fitur prediksi harus finite dan sesuai model.")
        logits = ((X - self.mean_) / self.std_) @ self.W_ + self.b_
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int32)


# =============================================================================
# 7. EVALUASI 4 KELAS & PAIRED BLOCK BOOTSTRAP (PROTOKOL v2.8 BAGIAN 9 & 10)
# =============================================================================
def evaluate_4class(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """
    Menghitung seluruh metrik Protokol Tahap 1 v2.8 Bagian 9 pada sampel valid:
    1. Precision, Recall, dan F1 Alga/Gulma (kelas 2).
    2. Proporsi Air Keruh (kelas 1) yang salah diprediksi sebagai Alga/Gulma (kelas 2)
       beserta pembilang dan penyebut.
    3. Proporsi Keramba (kelas 3) yang salah diprediksi sebagai Alga/Gulma (kelas 2)
       beserta pembilang dan penyebut.
    4. Confusion Matrix 4x4 (baris = rujukan, kolom = prediksi) & Macro-F1 4 kelas.
    """
    cm = np.zeros((4, 4), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < 4 and 0 <= p < 4:
            cm[t, p] += 1

    per_class = {}
    for c in range(4):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c])) - tp
        fn = int(np.sum(cm[c, :])) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}

    # Positif palsu pada Air Keruh (1 -> 2) dan Keramba (3 -> 2)
    turbid_total = int(np.sum(y_true == 1))
    turbid_as_algae = int(np.sum((y_true == 1) & (y_pred == 2)))
    turbid_fp_rate = turbid_as_algae / turbid_total if turbid_total > 0 else np.nan

    cage_total = int(np.sum(y_true == 3))
    cage_as_algae = int(np.sum((y_true == 3) & (y_pred == 2)))
    cage_fp_rate = cage_as_algae / cage_total if cage_total > 0 else np.nan

    f1_vals = [per_class[c]["f1"] for c in range(4) if np.isfinite(per_class[c]["f1"])]
    macro_available = float(np.mean(f1_vals)) if f1_vals else np.nan
    # Jangan menyebut rerata tiga kelas sebagai macro-F1 empat kelas.
    macro_f1 = macro_available if all(per_class[c]["support"] > 0 for c in range(4)) else np.nan

    return {
        "confusion_matrix": cm,
        "per_class": per_class,
        "algae_precision": per_class[2]["precision"],
        "algae_recall": per_class[2]["recall"],
        "algae_f1": per_class[2]["f1"],
        "turbid_to_algae_num": turbid_as_algae,
        "turbid_to_algae_den": turbid_total,
        "turbid_to_algae_rate": turbid_fp_rate,
        "cage_to_algae_num": cage_as_algae,
        "cage_to_algae_den": cage_total,
        "cage_to_algae_rate": cage_fp_rate,
        "macro_f1": macro_f1,
        "macro_f1_available_classes": macro_available,
    }


def paired_block_bootstrap_4class(
    y_true: np.ndarray,
    y_pred_b: np.ndarray,
    y_pred_c: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Protokol Tahap 1 v2.8 Bagian 10:
    Menggunakan 2.000 pengulangan dan interval persentil 95% dengan seed tetap
    untuk mengukur perubahan F1 Alga/Gulma (F1_C - F1_B) dan perubahan positif
    palsu Air Keruh/Keramba antarblok spasial. Mencatat pengulangan dengan
    penyebut nol.
    """
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(block_ids)
    block_map = {b: np.where(block_ids == b)[0] for b in unique_blocks}

    delta_algae_f1 = []
    delta_turbid_fp = []
    zero_denom_count = 0

    for _ in range(n_boot):
        chosen = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        idx = np.concatenate([block_map[b] for b in chosen])
        yt, pb, pc = y_true[idx], y_pred_b[idx], y_pred_c[idx]

        # Target utama adalah kelas 2 (Alga/Gulma). Jika kelas 2 tidak ada dalam bootstrap, catat zero-denom
        if np.sum(yt == 2) == 0:
            zero_denom_count += 1
            continue

        eb = evaluate_4class(yt, pb)
        ec = evaluate_4class(yt, pc)

        if np.isfinite(ec["algae_f1"]) and np.isfinite(eb["algae_f1"]):
            delta_algae_f1.append(ec["algae_f1"] - eb["algae_f1"])

        if np.isfinite(ec["turbid_to_algae_rate"]) and np.isfinite(eb["turbid_to_algae_rate"]):
            delta_turbid_fp.append(ec["turbid_to_algae_rate"] - eb["turbid_to_algae_rate"])

    arr_f1 = np.array(delta_algae_f1, dtype=np.float64)
    arr_fp = np.array(delta_turbid_fp, dtype=np.float64)

    f1_mean = float(np.mean(arr_f1)) if len(arr_f1) > 0 else np.nan
    f1_ci = (float(np.percentile(arr_f1, 2.5)), float(np.percentile(arr_f1, 97.5))) if len(arr_f1) > 0 else (np.nan, np.nan)
    fp_mean = float(np.mean(arr_fp)) if len(arr_fp) > 0 else np.nan
    fp_ci = (float(np.percentile(arr_fp, 2.5)), float(np.percentile(arr_fp, 97.5))) if len(arr_fp) > 0 else (np.nan, np.nan)

    return {
        "n_blocks": int(len(unique_blocks)),
        "zero_denom_runs": zero_denom_count,
        "delta_algae_f1_mean": f1_mean,
        "delta_algae_f1_ci95": f1_ci,
        "delta_turbid_fp_mean": fp_mean,
        "delta_turbid_fp_ci95": fp_ci,
    }


# =============================================================================
# 8. GENERATOR SIMULASI 4 KELAS & DUA MODE MASK (UNTUK UJI KODE SEBELUM PILOT)
# =============================================================================
def generate_synthetic_4class_reservoir(
    name: str, height: int = 96, width: int = 96, shift: float = 0.0, seed: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Membuat citra sintetis 6-band SR [B2, B3, B4, B8, B11, B12], peta SCL,
    label 4 kelas (0=Air Bersih, 1=Air Keruh, 2=Alga/Gulma, 3=Keramba), dan
    ID blok spasial (16 blok per waduk).
    CATATAN: Ini hanya untuk menguji kesiapan kode pipeline B & C (Bukan bukti
    kinerja citra waduk nyata!).
    """
    rng = np.random.default_rng(seed)
    rr, cc = np.indices((height, width))

    # Peta 4 kelas dalam petak 12x12 piksel sehingga tiap blok spasial memuat 4 kelas
    y_map = (((rr // 12) + (cc // 12)) % 4).astype(np.int32)

    # Blok spasial 4 x 4 = 16 blok (tiap blok 24 x 24 piksel = 240 x 240 m)
    bh, bw = height // 4, width // 4
    block_map = (rr // bh) * 4 + (cc // bw)

    # Profil 6 band SR: [B2, B3, B4, B8, B11, B12]
    profiles = {
        0: np.array([0.042, 0.052, 0.032, 0.018, 0.008, 0.005]),  # Air Bersih
        1: np.array([0.056, 0.088, 0.095, 0.102, 0.042, 0.024]) + shift,  # Air Keruh
        2: np.array([0.045, 0.084, 0.068, 0.155, 0.072, 0.038]),  # Alga/Gulma
        3: np.array([0.075, 0.085, 0.082, 0.135, 0.088, 0.058]),  # Keramba (KJA)
    }

    sr = np.zeros((height, width, 6), dtype=np.float64)
    for c_id, prof in profiles.items():
        sr[y_map == c_id] = prof

    sr += rng.normal(0.0, 0.015, size=sr.shape)

    # Tekstur B8: Air keruh halus, Alga/gulma bertekstur kanopi sedang, Keramba bertekstur kisi tajam
    checker = (((rr + cc) % 2) * 2 - 1).astype(np.float64)
    grid_kja = (((rr % 3 == 0) | (cc % 3 == 0)).astype(np.float64) - 0.5) * 2.0

    algae_mask = y_map == 2
    cage_mask = y_map == 3
    sr[algae_mask, SR_IDX["B8"]] += checker[algae_mask] * 0.045
    sr[cage_mask, SR_IDX["B8"]] += grid_kja[cage_mask] * 0.075

    # Sub-zona air keruh ekstrem & keramba yang secara spektral mirip alga/gulma
    overlap_turbid = (y_map == 1) & (((rr // 6 + cc // 6) % 3) == 0)
    sr[overlap_turbid, SR_IDX["B8"]] += 0.048
    sr[overlap_turbid, SR_IDX["B11"]] += 0.025

    sr = np.clip(sr, 0.001, 0.90)

    # Buat peta SCL: mayoritas 6 (Water) atau 4 (Vegetation di dalam waduk),
    # sebagian kecil diberi SCL 3 (bayangan awan) dan SCL 9 (awan tebal)
    scl = np.full((height, width), 6, dtype=np.int32)
    scl[y_map == 2] = 4  # SCL 4 (Vegetation) di dalam batas waduk tetap dipertahankan!
    scl[4:8, 4:8] = 9    # Awan tebal (dikeluarkan pada Mode Ketat & Diagnostik)
    scl[20:26, 20:26] = 3  # Bayangan awan (dikeluarkan di Mode Ketat, dipertahankan di Mode Diagnostik)

    return sr, scl, y_map, block_map


# =============================================================================
# 9. PEMUAT DATA ILMIAH RIIL GEOTIFF & RASTERISASI LABEL GEOJSON
# =============================================================================
def load_reservoir_stack(stack_path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Membaca stack GeoTIFF ilmiah 7-band (B2, B3, B4, B8, B11, B12 Float32 + SCL).
    Mengembalikan (sr_6band_h_w_6, scl_map_h_w, profile).
    """
    if not RASTERIO_AVAILABLE:
        raise ImportError("Modul 'rasterio' dibutuhkan untuk membaca citra GeoTIFF riil.")
    with rasterio.open(stack_path) as src:
        data = src.read()
        profile = src.profile
    # Bands 0..5: B2, B3, B4, B8, B11, B12 -> bentuk (H, W, 6)
    sr_6band = np.transpose(data[:6], (1, 2, 0)).astype(np.float64)
    scl_map = data[6].astype(np.int32)
    return sr_6band, scl_map, profile


def rasterize_labels_from_geojson(
    geojson_path: str, reference_tif_path: str
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Merasterisasi poligon label konsensus GeoJSON ke grid spasial citra GeoTIFF acuan.
    Mengembalikan: (y_label_map, spatial_block_map, metadata_dict)
    """
    if not RASTERIO_AVAILABLE:
        raise ImportError("Modul 'rasterio' dibutuhkan untuk rasterisasi label GeoJSON.")

    with rasterio.open(reference_tif_path) as src:
        out_shape = src.shape
        transform = src.transform
        crs = src.crs

    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    # Pemetaan kode label ke angka kelas 4-target:
    # 0 = Air Bersih, 1 = Air Keruh, 2 = Alga/Gulma, 3 = Keramba, 99 = Ambigu/Tidak teramati
    label_mapping = {
        "A": 0, "W": 0, "air_bersih": 0, "jernih": 0,
        "air_keruh": 1, "keruh": 1,
        "G": 2, "gulma": 2, "alga": 2,
        "K": 3, "keramba": 3, "kja": 3,
        "X": UNOBSERVED_OR_AMBIGUOUS,
    }

    shapes_label = []
    shapes_block = []
    block_id_to_int = {}
    pixel_overrides = []

    for feat in gj["features"]:
        geom = feat["geometry"]
        geom_utm = transform_geom("EPSG:4326", crs, geom)
        props = feat["properties"]

        if "class_id" in props and isinstance(props["class_id"], int):
            code = props["class_id"]
        else:
            lbl = props.get("consensus_label", props.get("review_2", "X"))
            if isinstance(lbl, int):
                code = lbl
            else:
                lbl_str = str(lbl).strip()
                code = label_mapping.get(lbl_str.lower(), label_mapping.get(lbl_str, UNOBSERVED_OR_AMBIGUOUS))

        blk_str = props.get("spatial_block_id", props.get("block_id", f"B{len(block_id_to_int)+1:02d}"))
        if blk_str not in block_id_to_int:
            block_id_to_int[blk_str] = len(block_id_to_int) + 1
        blk_num = block_id_to_int[blk_str]

        shapes_label.append((geom_utm, code))
        shapes_block.append((geom_utm, blk_num))
        if "pixel_review" in props:
            review = props["pixel_review"]
            if review.get("crs") != str(crs):
                raise ValueError("CRS review piksel harus sama dengan grid acuan")
            for point in review["pixels"]:
                col_f, row_f = (~transform) * (point["x_utm"], point["y_utm"])
                col, row = int(np.floor(col_f)), int(np.floor(row_f))
                if not (0 <= row < out_shape[0] and 0 <= col < out_shape[1]):
                    raise ValueError("Piksel review berada di luar raster acuan")
                centre = transform * (col + .5, row + .5)
                if not np.allclose(centre, (point["x_utm"], point["y_utm"]), atol=1e-5, rtol=0):
                    raise ValueError("Review piksel tidak cocok dengan resolusi/grid acuan")
                value = point["review_class_id"]
                if value not in (*CLASS_NAMES, UNOBSERVED_OR_AMBIGUOUS):
                    raise ValueError("Kode kelas review piksel tidak dikenal")
                pixel_overrides.append((row, col, value, blk_num))

    y_map = rasterize(shapes_label, out_shape=out_shape, transform=transform, fill=UNOBSERVED_OR_AMBIGUOUS, dtype=np.int32)
    blk_map = rasterize(shapes_block, out_shape=out_shape, transform=transform, fill=0, dtype=np.int32)
    for row, col, value, blk_num in pixel_overrides:
        if blk_map[row, col] != blk_num:
            raise ValueError("Piksel review berada di luar petak/blok sumbernya")
        y_map[row, col] = value

    return y_map, blk_map, {"block_mapping": block_id_to_int,
                            "pixel_review_overrides": len(pixel_overrides),
                            "dataset_readiness": gj.get("dataset_readiness")}


def run_real_reservoir_experiment(
    stack_path: str,
    geojson_path: str,
    train_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Menjalankan pipeline B vs C pada data citra satelit ilmiah riil dan label konsensus.
    """
    print("\n" + "=" * 78)
    print("EKSEKUSI PIPELINE 4 KELAS (B VS C) PADA CITRA WADUK NYATA")
    print(f"Raster Stack : {stack_path}")
    print(f"Label GeoJSON: {geojson_path}")
    print("=" * 78)

    sr_6band, scl_map, profile = load_reservoir_stack(stack_path)
    y_map, blk_map, meta_lbl = rasterize_labels_from_geojson(geojson_path, stack_path)

    # 1. Mask Kualitas Dua Mode
    masks = build_quality_masks(sr_6band, scl_map, buffer_pixels=2)
    x_b, valid_b = extract_features_b(sr_6band, masks["valid_strict"])

    # 2. Identifikasi blok spasial berlabel valid (kelas 0, 1, 2, 3)
    labeled_pixels = (y_map != UNOBSERVED_OR_AMBIGUOUS) & valid_b
    unique_blocks = np.unique(blk_map[labeled_pixels])
    print(f"Blok spasial berlabel valid ditemukan: {len(unique_blocks)} blok -> {unique_blocks}")

    rng = np.random.default_rng(seed)
    shuffled_blocks = rng.permutation(unique_blocks)
    n_train_blocks = max(1, int(len(unique_blocks) * train_ratio))
    train_blocks = set(shuffled_blocks[:n_train_blocks])
    val_blocks = set(shuffled_blocks[n_train_blocks:])
    print(f"Pembagian Blok: Latih ({len(train_blocks)} blok) = {sorted(train_blocks)} | Validasi ({len(val_blocks)} blok) = {sorted(val_blocks)}")

    train_pixel_mask = valid_b & np.isin(blk_map, list(train_blocks)) & (y_map != UNOBSERVED_OR_AMBIGUOUS)
    val_pixel_mask = valid_b & np.isin(blk_map, list(val_blocks)) & (y_map != UNOBSERVED_OR_AMBIGUOUS)

    print(f"Jumlah Piksel Latih: {np.sum(train_pixel_mask)} | Piksel Validasi: {np.sum(val_pixel_mask)}")

    # 3. Kuantisasi GLCM B8 dipelajari HANYA dari sampel latih (anti-leakage)
    b8_train = sr_6band[..., SR_IDX["B8"]][train_pixel_mask]
    vmin_q = float(np.percentile(b8_train, 1))
    vmax_q = float(np.percentile(b8_train, 99))

    glcm_stack, valid_glcm = compute_glcm_b8_no_nodata_fill(
        sr_6band[..., SR_IDX["B8"]], valid_b, vmin_q, vmax_q, window_size=5, levels=16
    )
    x_c = np.concatenate([x_b, glcm_stack], axis=-1)

    # 4. Irisan Sampel Valid B & C
    shared_train = train_pixel_mask & valid_glcm
    shared_val = val_pixel_mask & valid_glcm
    print(f"Irisan Valid B&C: Latih = {np.sum(shared_train)} | Validasi = {np.sum(shared_val)}")

    # 5. Fit Model B dan Model C
    n_classes = 4
    model_b = MultinomialLogisticL2(l2_lambda=1.0, lr=0.2, max_iter=600).fit(
        x_b[shared_train], y_map[shared_train], n_classes=n_classes
    )
    model_c = MultinomialLogisticL2(l2_lambda=1.0, lr=0.2, max_iter=600).fit(
        x_c[shared_train], y_map[shared_train], n_classes=n_classes
    )

    # 6. Evaluasi pada data validasi
    yt = y_map[shared_val]
    blks = blk_map[shared_val]
    pb = model_b.predict(x_b[shared_val])
    pc = model_c.predict(x_c[shared_val])

    res_b = evaluate_4class(yt, pb)
    res_c = evaluate_4class(yt, pc)
    boot = paired_block_bootstrap_4class(yt, pb, pc, blks, n_boot=2000, seed=seed)

    print("\n" + "=" * 78)
    print("HASIL EVALUASI VALIDASI SPASIAL INDEPENDEN (CITRA WADUK NYATA)")
    print("=" * 78)
    print(f"{'Konfigurasi':<20} | {'F1 Alga/Gulma (Prec / Rec)':<28} | {'FP Air Keruh':<15} | {'FP Keramba':<15}")
    print("-" * 78)
    for label, r in [("B (8 Fitur Spektral)", res_b), ("C (Spek + GLCM B8)", res_c)]:
        f1_str = f"{r['algae_f1']:.3f} ({r['algae_precision']:.2f} / {r['algae_recall']:.2f})"
        tk_str = f"{r['turbid_to_algae_num']}/{r['turbid_to_algae_den']} ({r['turbid_to_algae_rate']*100:.1f}%)" if r['turbid_to_algae_den'] > 0 else "N/A"
        kj_str = f"{r['cage_to_algae_num']}/{r['cage_to_algae_den']} ({r['cage_to_algae_rate']*100:.1f}%)" if r['cage_to_algae_den'] > 0 else "N/A"
        print(f"{label:<20} | {f1_str:<28} | {tk_str:<15} | {kj_str:<15}")

    print(f"\nMacro-F1 4 Kelas: B = {res_b['macro_f1']:.3f} -> C = {res_c['macro_f1']:.3f}")
    print(f"Paired Block Bootstrap (2000 iterasi, {boot['n_blocks']} blok):")
    print(f"  Delta F1 Alga/Gulma (C - B) = {boot['delta_algae_f1_mean']:+.3f} (CI 95%: [{boot['delta_algae_f1_ci95'][0]:+.3f}, {boot['delta_algae_f1_ci95'][1]:+.3f}])")

    return {
        "res_b": res_b,
        "res_c": res_c,
        "bootstrap": boot,
        "model_b": model_b,
        "model_c": model_c,
    }


# =============================================================================
# 10. EKSEKUSI PIPELINE LENGKAP
# =============================================================================
def run_full_pipeline() -> None:
    # 1. Jalankan 5 uji aritmetika wajib Spesifikasi Tahap 2 Bagian 11
    run_stage2_arithmetic_checks()

    print("=" * 78)
    print("SIMULASI PIPELINE 4 KELAS (B VS C) — PROTOKOL v2.8 & SPESIFIKASI v1.9")
    print("Catatan: Hasil di bawah adalah uji kesiapan kode pada data sintetis,")
    print("         BUKAN hasil eksperimen citra waduk nyata.")
    print("=" * 78)

    datasets = {
        "Cirata (Waduk Pengembangan)": generate_synthetic_4class_reservoir("Cirata", shift=0.000, seed=11),
        "Saguling (Waduk Uji 1)": generate_synthetic_4class_reservoir("Saguling", shift=0.006, seed=22),
        "Jatiluhur (Waduk Uji 2)": generate_synthetic_4class_reservoir("Jatiluhur", shift=0.010, seed=33),
    }

    # Pelajari parameter kuantisasi GLCM B8 dan model hanya dari Waduk Pengembangan (blok latih < 10)
    sr_dev, scl_dev, y_dev, blk_dev = datasets["Cirata (Waduk Pengembangan)"]
    masks_dev = build_quality_masks(sr_dev, scl_dev, buffer_pixels=2)
    x_b_dev, valid_b_dev = extract_features_b(sr_dev, masks_dev["valid_strict"])

    train_pixel_mask = valid_b_dev & (blk_dev < 10)
    b8_train_vals = sr_dev[..., SR_IDX["B8"]][train_pixel_mask]
    vmin_q = float(np.percentile(b8_train_vals, 1))
    vmax_q = float(np.percentile(b8_train_vals, 99))

    glcm_dev, valid_glcm_dev = compute_glcm_b8_no_nodata_fill(
        sr_dev[..., SR_IDX["B8"]], valid_b_dev, vmin_q, vmax_q, window_size=5, levels=16
    )
    x_c_dev = np.concatenate([x_b_dev, glcm_dev], axis=-1)

    # Gunakan IRISAN SAMPEL VALID B & C pada blok latih
    shared_train_mask = valid_b_dev & valid_glcm_dev & (blk_dev < 10)
    model_b = MultinomialLogisticL2(l2_lambda=1.0, lr=0.25, max_iter=600).fit(
        x_b_dev[shared_train_mask], y_dev[shared_train_mask], n_classes=4
    )
    model_c = MultinomialLogisticL2(l2_lambda=1.0, lr=0.25, max_iter=600).fit(
        x_c_dev[shared_train_mask], y_dev[shared_train_mask], n_classes=4
    )

    # Evaluasi pada validasi spasial Cirata (blok >= 10) serta waduk uji Saguling & Jatiluhur
    for name, (sr, scl, y_map, blk_map) in datasets.items():
        masks = build_quality_masks(sr, scl, buffer_pixels=2)
        x_b, valid_b = extract_features_b(sr, masks["valid_strict"])
        glcm, valid_glcm = compute_glcm_b8_no_nodata_fill(
            sr[..., SR_IDX["B8"]], valid_b, vmin_q, vmax_q, window_size=5, levels=16
        )
        x_c = np.concatenate([x_b, glcm], axis=-1)

        region_mask = (blk_map >= 10) if "Pengembangan" in name else np.ones_like(y_map, dtype=bool)
        n_total_region = int(np.sum(region_mask))
        n_valid_b = int(np.sum(region_mask & valid_b))
        n_shared_bc = int(np.sum(region_mask & valid_b & valid_glcm))

        eval_mask = region_mask & valid_b & valid_glcm & (y_map != UNOBSERVED_OR_AMBIGUOUS)
        yt = y_map[eval_mask]
        blks = blk_map[eval_mask]
        pb = model_b.predict(x_b[eval_mask])
        pc = model_c.predict(x_c[eval_mask])

        res_b = evaluate_4class(yt, pb)
        res_c = evaluate_4class(yt, pc)
        boot = paired_block_bootstrap_4class(yt, pb, pc, blks, n_boot=2000, seed=42)

        cov_b_pct = 100.0 * n_valid_b / n_total_region
        cov_bc_pct = 100.0 * n_shared_bc / n_total_region
        loss_glcm_pct = cov_b_pct - cov_bc_pct

        print(f"\n>>> {name}")
        print(
            f"  [Cakupan Mode Ketat] Valid B = {n_valid_b}/{n_total_region} ({cov_b_pct:.1f}%) | "
            f"Irisan Valid B&C = {n_shared_bc}/{n_total_region} ({cov_bc_pct:.1f}%) | "
            f"Kehilangan tepi jendela GLCM = {loss_glcm_pct:.1f}%"
        )
        print("-" * 78)
        print(
            f"{'Konfigurasi':<18} | {'F1 Alga/Gulma (Prec / Rec)':<28} | "
            f"{'FP Air Keruh->Alga':<18} | {'FP Keramba->Alga':<18}"
        )
        print("-" * 78)
        for label, r in [("B (8 Fitur Spek)", res_b), ("C (Spek + GLCM B8)", res_c)]:
            f1_str = f"{r['algae_f1']:.3f} ({r['algae_precision']:.2f} / {r['algae_recall']:.2f})"
            tk_str = f"{r['turbid_to_algae_num']}/{r['turbid_to_algae_den']} ({r['turbid_to_algae_rate']*100:4.1f}%)"
            kj_str = f"{r['cage_to_algae_num']}/{r['cage_to_algae_den']} ({r['cage_to_algae_rate']*100:4.1f}%)"
            print(f"{label:<18} | {f1_str:<28} | {tk_str:<18} | {kj_str:<18}")

        print(
            f"  [Macro-F1 4 Kelas] B = {res_b['macro_f1']:.3f} -> C = {res_c['macro_f1']:.3f}"
        )
        print(
            f"  [Paired Block Bootstrap 2000x ({boot['n_blocks']} blok, zero-denom={boot['zero_denom_runs']})]"
            f"\n    Delta F1 Alga/Gulma (C - B)    = {boot['delta_algae_f1_mean']:+.3f} "
            f"(CI 95%: [{boot['delta_algae_f1_ci95'][0]:+.3f}, {boot['delta_algae_f1_ci95'][1]:+.3f}])"
            f"\n    Delta FP Air Keruh (C - B)     = {boot['delta_turbid_fp_mean']*100:+.2f}% "
            f"(CI 95%: [{boot['delta_turbid_fp_ci95'][0]*100:+.2f}%, {boot['delta_turbid_fp_ci95'][1]*100:+.2f}%])"
        )


if __name__ == "__main__":
    # Pra-tubes hanya menyiapkan citra, kualitas dan indeks. Fungsi ML di atas
    # dipertahankan untuk tahap tubes dan tidak dipanggil oleh pintu masuk ini.
    from scripts.olah_pra_tubes import main
    main()
