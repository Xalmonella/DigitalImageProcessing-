"""Konfigurasi terpusat: direktori proyek, konstanta kelas, dan preset waduk."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from src.fitur_pcd import NAMA_KELAS, WARNA_KELAS_HEX

ROOT = Path(__file__).resolve().parents[1]

# Direktori data & masukan
DATASET_CITRA_DIR = ROOT / "dataset" / "citra_satelit"
DATASET_SAMPEL_DIR = ROOT / "dataset" / "sampel_anotasi"
INPUT_CITRA_DIR = ROOT / "input_citra"

# Direktori keluaran & artefak model
HASIL_DIR = ROOT / "hasil"
MODEL_PATH = HASIL_DIR / "model" / "model_deteksi_waduk.joblib"
EVAL_JSON_PATH = HASIL_DIR / "model" / "ringkasan_evaluasi.json"
EVAL_IMG_DIR = HASIL_DIR / "evaluasi"
SAMPEL_IMG_DIR = HASIL_DIR / "visualisasi_sampel"
PETA_UTAMA_DIR = HASIL_DIR / "peta_klasifikasi"
UJI_LAIN_DIR = HASIL_DIR / "uji_waduk_lain"

# Direktori khusus keluaran sesi pengujian Streamlit (terpisah agar repositori tetap rapi)
STREAMLIT_OUT_DIR = HASIL_DIR / "streamlit_runs"
STREAMLIT_UPLOAD_DIR = STREAMLIT_OUT_DIR / "uploads"
STREAMLIT_PRED_DIR = STREAMLIT_OUT_DIR / "prediksi"

# Preset koordinat BBOX [west, south, east, north] beberapa waduk/danau Indonesia
PRESET_WADUK: Dict[str, Tuple[float, float, float, float]] = {
    "Waduk Cirata (Jawa Barat)": (107.20, -6.78, 107.36, -6.62),
    "Waduk Saguling (Jawa Barat)": (107.35, -6.97, 107.50, -6.86),
    "Waduk Jatiluhur (Jawa Barat)": (107.31, -6.62, 107.45, -6.50),
    "Waduk Jatigede (Jawa Barat)": (108.05, -6.95, 108.15, -6.85),
    "Waduk Gajah Mungkur (Jawa Tengah)": (110.85, -7.97, 110.97, -7.86),
    "Danau Rawa Pening (Jawa Tengah)": (110.40, -7.32, 110.47, -7.25),
    "Waduk Wadaslintang (Jawa Tengah)": (109.76, -7.64, 109.83, -7.56),
    "Waduk Sutami / Karangkates (Jawa Timur)": (112.43, -8.19, 112.51, -8.12),
    "Waduk Bilibili (Sulawesi Selatan)": (119.55, -5.31, 119.65, -5.24),
    "Danau Singkarak (Sumatera Barat)": (100.48, -0.72, 100.60, -0.53),
}

__all__ = [
    "ROOT",
    "DATASET_CITRA_DIR",
    "DATASET_SAMPEL_DIR",
    "INPUT_CITRA_DIR",
    "HASIL_DIR",
    "MODEL_PATH",
    "EVAL_JSON_PATH",
    "EVAL_IMG_DIR",
    "SAMPEL_IMG_DIR",
    "PETA_UTAMA_DIR",
    "UJI_LAIN_DIR",
    "STREAMLIT_OUT_DIR",
    "STREAMLIT_UPLOAD_DIR",
    "STREAMLIT_PRED_DIR",
    "PRESET_WADUK",
    "NAMA_KELAS",
    "WARNA_KELAS_HEX",
]
