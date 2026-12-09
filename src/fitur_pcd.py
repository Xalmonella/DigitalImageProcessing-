"""Ekstraksi fitur PCD untuk citra satelit Sentinel-2 L2A waduk Indonesia.

Mencakup tahapan utama pengolahan citra digital:
- Kalibrasi reflektansi permukaan (SR) dan masking kualitas (SCL + sun glint)
- Segmentasi badan air waduk berbasis indeks air & operasi morfologi
- Perhitungan indeks spektral tahan kabut (NDVI, FAI, MNDWI, NDWI, selisih kanal)
- Ekstraksi tekstur orde kedua GLCM (jendela 5x5 pada kanal B8 NIR)
- Peregangan kontras histogram & koreksi gamma untuk tampilan visual
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rasterio
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    label,
    uniform_filter,
)

# Konstanta kelas dan parameter spektral Sentinel-2
NAMA_KELAS = {
    0: "Air Bersih",
    1: "Air Keruh",
    2: "Alga/Gulma",
    3: "Keramba (KJA)",
}
WARNA_KELAS_HEX = {
    0: "#1e5fbe",  # Biru
    1: "#be8c3c",  # Cokelat
    2: "#2db446",  # Hijau
    3: "#b941af",  # Ungu
    99: "#d2d2d2", # Abu-abu (tidak teramati / luar waduk / sun glint)
}
WARNA_KELAS_RGB = np.full((256, 3), 210, dtype=np.uint8)
WARNA_KELAS_RGB[0] = [30, 95, 190]
WARNA_KELAS_RGB[1] = [190, 140, 60]
WARNA_KELAS_RGB[2] = [45, 180, 70]
WARNA_KELAS_RGB[3] = [185, 65, 175]

KODE_TIDAK_TERAMATI = 99
NODATA_VAL = -9999.0
FAI_K = (835.0 - 665.0) / (1610.0 - 665.0)  # Rasio panjang gelombang nominal B4, B8, B11
EPS_DENOM = 1e-6

NAMA_FITUR_SPEKTRAL = [
    "NDVI",
    "FAI",
    "MNDWI",
    "NDWI",
    "G_minus_B",
    "R_minus_B",
    "B8_minus_B11",
    "B3_sr",
    "B4_sr",
    "B8_sr",
]
NAMA_FITUR_TEKSTUR = [
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_std_quant_B8",
    "local_std_raw_B8",
    "local_range_raw_B8",
]
NAMA_FITUR_LENGKAP = NAMA_FITUR_SPEKTRAL + NAMA_FITUR_TEKSTUR


def baca_citra_sentinel2(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], dict, float, bool]:
    """Membaca GeoTIFF Sentinel-2 (min. 6 band SR + opsional SCL) dan menghitung luas piksel (Ha)."""
    with rasterio.open(path) as src:
        if src.count < 6:
            raise ValueError(
                f"Berkas {path.name} hanya memiliki {src.count} band. "
                "Diperlukan minimal 6 band [B2, B3, B4, B8, B11, B12]."
            )
        raw = src.read()
        profile = src.profile.copy()
        res_x, res_y = abs(float(src.res[0])), abs(float(src.res[1]))
        luas_piksel_ha = (res_x * res_y) / 10000.0

    sr = raw[:6].transpose(1, 2, 0).astype(np.float64)
    scl = raw[6] if raw.shape[0] >= 7 else None

    # Konversi otomatis apabila masukan masih berskala DN (0-10000)
    nilai_valid = sr[np.isfinite(sr) & (sr != NODATA_VAL)]
    konversi_dn = False
    if nilai_valid.size > 0 and np.percentile(nilai_valid, 95) > 2.0:
        sr = np.where(np.isfinite(sr) & (sr != NODATA_VAL), sr * 0.0001, np.nan)
        konversi_dn = True
    else:
        sr = np.where(np.isfinite(sr) & (sr != NODATA_VAL), sr, np.nan)

    return sr, scl, profile, luas_piksel_ha, konversi_dn


def buat_mask_kualitas(sr: np.ndarray, scl: Optional[np.ndarray]) -> np.ndarray:
    """Membentuk mask piksel bersih dari awan, bayangan awan, dan nilai nodata."""
    valid = np.all(np.isfinite(sr) & (sr >= -0.05) & (sr <= 1.5), axis=-1)
    if scl is not None:
        kelas_buruk = np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
        buffer_awan = binary_dilation(np.isin(scl, [3, 8, 9, 10]), iterations=2)
        valid &= (~kelas_buruk) & (~buffer_awan)
    return valid


def deteksi_sun_glint(sr: np.ndarray, mask_kualitas: np.ndarray) -> np.ndarray:
    """Mendeteksi silau matahari (sun glint) permukaan air berdasarkan pantulan SWIR2 tinggi dan homogen."""
    b8, b11, b12 = sr[..., 3], sr[..., 4], sr[..., 5]
    b8_clean = np.nan_to_num(b8, nan=0.0)
    mean_b8 = uniform_filter(b8_clean, size=5)
    mean_sq = uniform_filter(b8_clean * b8_clean, size=5)
    std_b8 = np.sqrt(np.maximum(mean_sq - mean_b8 * mean_b8, 0.0))

    glint = (
        mask_kualitas
        & (b12 > 0.025)
        & (b11 > 0.030)
        & (np.abs(b8 - b11) < 0.025)
        & (std_b8 < 0.006)
    )
    return glint


def buat_mask_waduk_otomatis(sr: np.ndarray, mask_kualitas: np.ndarray) -> np.ndarray:
    """Segmentasi otomatis badan air waduk termasuk hamparan eceng gondok terapung (tanpa batas manual)."""
    b3, b8, b11, b12 = sr[..., 1], sr[..., 3], sr[..., 4], sr[..., 5]
    denom = b3 + b11
    mndwi = np.where(np.abs(denom) > EPS_DENOM, (b3 - b11) / denom, np.nan)

    benih_air = mask_kualitas & (mndwi > 0.10) & (b8 < 0.08)
    lbl, jumlah = label(benih_air)
    if jumlah == 0:
        return np.zeros(mask_kualitas.shape, dtype=bool)

    ukuran = np.bincount(lbl.ravel())
    ukuran[0] = 0
    maks_ukuran = int(ukuran.max())
    id_utama = np.where(ukuran >= max(100, int(0.03 * maks_ukuran)))[0]
    inti_air = np.isin(lbl, id_utama)

    # Sertakan vegetasi basah terapung & keramba yang terhubung ke badan air (B11 rendah dibanding hutan darat)
    permukaan_basah = mask_kualitas & (mndwi > -0.40) & (b11 < 0.128) & (b12 < 0.058)
    basah_bersih = inti_air | binary_opening(permukaan_basah, iterations=1)
    lbl2, _ = label(basah_bersih)
    id_terhubung = np.unique(lbl2[inti_air & (lbl2 > 0)])
    domain_dasar = np.isin(lbl2, id_terhubung)

    # Tutup lubang kecil di dalam danau (<= 10 Ha) tanpa menutup pulau daratan besar
    lubang = binary_fill_holes(domain_dasar) & (~domain_dasar)
    lbl_h, _ = label(lubang)
    uk_h = np.bincount(lbl_h.ravel())
    lubang_kecil = np.isin(lbl_h, np.where((uk_h > 0) & (uk_h <= 1000))[0])

    mask_akhir = binary_dilation(domain_dasar | lubang_kecil, iterations=2)
    daratan_kering = (b11 > 0.14) & (mndwi < -0.42)
    return mask_akhir & (~daratan_kering)


def ekstrak_fitur_spektral(sr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung 10 fitur spektral dan indeks rasio yang tahan terhadap variasi kabut tipis."""
    b2, b3, b4, b8, b11 = sr[..., 0], sr[..., 1], sr[..., 2], sr[..., 3], sr[..., 4]
    finite = mask & np.all(np.isfinite(sr[..., :5]), axis=-1)

    d_ndvi = b8 + b4
    d_mndwi = b3 + b11
    d_ndwi = b3 + b8
    ok = finite & (np.abs(d_ndvi) > EPS_DENOM) & (np.abs(d_mndwi) > EPS_DENOM) & (np.abs(d_ndwi) > EPS_DENOM)

    ndvi = np.full(b8.shape, np.nan, dtype=np.float64)
    mndwi = np.full(b8.shape, np.nan, dtype=np.float64)
    ndwi = np.full(b8.shape, np.nan, dtype=np.float64)
    np.divide(b8 - b4, d_ndvi, out=ndvi, where=ok)
    np.divide(b3 - b11, d_mndwi, out=mndwi, where=ok)
    np.divide(b3 - b8, d_ndwi, out=ndwi, where=ok)

    fai = b8 - (b4 + (b11 - b4) * FAI_K)
    g_minus_b = b3 - b2
    r_minus_b = b4 - b2
    b8_minus_b11 = b8 - b11

    fitur = np.stack([ndvi, fai, mndwi, ndwi, g_minus_b, r_minus_b, b8_minus_b11, b3, b4, b8], axis=-1)
    fitur[~ok] = np.nan
    return fitur, ok


def hitung_tekstur_glcm_b8(
    b8: np.ndarray,
    mask: np.ndarray,
    lo: float,
    hi: float,
    levels: int = 16,
    window: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung 4 fitur GLCM (jarak 1, horizontal+vertikal) + 2 kontras lokal B8 (vektorisasi NumPy)."""
    h, w = b8.shape
    rad = window // 2
    out = np.full((h, w, 6), np.nan, dtype=np.float64)
    ok_out = np.zeros((h, w), dtype=bool)
    if h < window or w < window:
        return out, ok_out

    rentang = max(hi - lo, EPS_DENOM)
    q_b8 = np.clip(((b8 - lo) / rentang) * (levels - 1), 0, levels - 1)
    q_int = np.where(mask & np.isfinite(b8), np.rint(q_b8), -1).astype(np.float64)

    win_m = np.lib.stride_tricks.sliding_window_view(mask, (window, window))
    valid_c = np.all(win_m, axis=(-2, -1))
    if not valid_c.any():
        return out, ok_out

    win_q = np.lib.stride_tricks.sliding_window_view(q_int, (window, window))[valid_c]
    win_r = np.lib.stride_tricks.sliding_window_view(b8, (window, window))[valid_c]

    diff_h = np.abs(win_q[:, :, :-1] - win_q[:, :, 1:]).reshape(len(win_q), -1)
    diff_v = np.abs(win_q[:, :-1, :] - win_q[:, 1:, :]).reshape(len(win_q), -1)
    diffs = np.concatenate([diff_h, diff_v], axis=1)

    contrast = np.mean(diffs * diffs, axis=1)
    dissimilarity = np.mean(diffs, axis=1)
    homogeneity = np.mean(1.0 / (1.0 + diffs * diffs), axis=1)
    std_q = np.std(win_q, axis=(-2, -1))
    std_raw = np.std(win_r, axis=(-2, -1))
    rng_raw = np.max(win_r, axis=(-2, -1)) - np.min(win_r, axis=(-2, -1))

    ok_out[rad:-rad, rad:-rad] = valid_c
    out[ok_out] = np.column_stack([contrast, dissimilarity, homogeneity, std_q, std_raw, rng_raw])
    return out, ok_out


def ekstrak_fitur_patch(
    sr_patch: np.ndarray,
    mask_patch: np.ndarray,
    lo: float,
    hi: float,
    levels: int = 16,
    window: int = 5,
) -> Tuple[np.ndarray, bool]:
    """Ekstraksi 16 fitur (10 spektral + 6 tekstur) pada piksel tengah patch berukuran window x window."""
    c = sr_patch.shape[0] // 2
    if not np.all(mask_patch):
        return np.full(16, np.nan), False
    spec, ok_s = ekstrak_fitur_spektral(sr_patch, mask_patch)
    if not ok_s[c, c]:
        return np.full(16, np.nan), False
    tex, ok_t = hitung_tekstur_glcm_b8(sr_patch[..., 3], mask_patch, lo, hi, levels=levels, window=window)
    if not ok_t[c, c]:
        return np.full(16, np.nan), False
    vec = np.concatenate([spec[c, c], tex[c, c]])
    return vec, bool(np.all(np.isfinite(vec)))


def ekstrak_fitur_tile(
    sr_pad: np.ndarray,
    mask_pad: np.ndarray,
    lo: float,
    hi: float,
    core_slice: tuple,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ekstraksi 16 fitur untuk pemrosesan raster penuh secara bertahap (tiled)."""
    spec, ok_s = ekstrak_fitur_spektral(sr_pad, mask_pad)
    tex, ok_t = hitung_tekstur_glcm_b8(sr_pad[..., 3], mask_pad, lo, hi)
    fitur = np.concatenate([spec[core_slice], tex[core_slice]], axis=-1)
    valid = ok_s[core_slice] & ok_t[core_slice] & np.all(np.isfinite(fitur), axis=-1)
    return fitur, valid


def buat_rgb_tampilan(sr: np.ndarray, mask_kualitas: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    """Membentuk citra RGB 8-bit dengan peregangan kontras bebas-awan dan koreksi gamma."""
    valid_rgb = np.all(np.isfinite(sr[..., :3]), axis=-1)
    mask_persentil = mask_kualitas if mask_kualitas.any() else valid_rgb

    rgb = np.zeros((*valid_rgb.shape, 3), dtype=np.float64)
    for idx_out, idx_band in enumerate([2, 1, 0]):  # B4=R, B3=G, B2=B
        band = sr[..., idx_band]
        vals = band[mask_persentil]
        if vals.size == 0:
            continue
        p_low, p_high = np.percentile(vals, [1.5, 98.5])
        norm = np.clip((band - p_low) / max(p_high - p_low, EPS_DENOM), 0.0, 1.0)
        rgb[..., idx_out] = np.where(valid_rgb, np.nan_to_num(norm) ** gamma, 0.0)

    rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    # Pertahankan piksel awan agar tetap tampak terang pada komposit RGB
    if mask_kualitas.any():
        awan = valid_rgb & (~mask_kualitas)
        for idx_out, idx_band in enumerate([2, 1, 0]):
            band = sr[..., idx_band]
            p_low, p_high = np.percentile(band[valid_rgb], [1.5, 98.5])
            norm = np.clip((band - p_low) / max(p_high - p_low, EPS_DENOM), 0.0, 1.0)
            rgb_u8[awan, idx_out] = np.clip(norm[awan] * 255.0, 0, 255).astype(np.uint8)

    return rgb_u8
