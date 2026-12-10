"""Layanan data, cache model, eksekusi prediksi, dan manajemen berkas Streamlit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import streamlit as st

from app_ui.config import (
    DATASET_CITRA_DIR,
    EVAL_JSON_PATH,
    INPUT_CITRA_DIR,
    MODEL_PATH,
    STREAMLIT_PRED_DIR,
    STREAMLIT_UPLOAD_DIR,
)
from src.prediksi_waduk import proses_satu_citra


@st.cache_resource(show_spinner="Memuat model Random Forest + GLCM...")
def muat_model() -> Tuple[Optional[dict], Optional[str]]:
    """Memuat bundle model terlatih dari hasil/model/model_deteksi_waduk.joblib."""
    if not MODEL_PATH.exists():
        return None, (
            f"Model belum ditemukan di `{MODEL_PATH}`. "
            "Jalankan `python -m src.latih_dan_evaluasi` terlebih dahulu."
        )
    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle, None
    except Exception as exc:
        return None, f"Gagal memuat model: {exc}"


@st.cache_data(show_spinner=False)
def muat_evaluasi() -> Optional[Dict[str, Any]]:
    """Membaca ringkasan metrik evaluasi model (Spatial CV & LORO)."""
    if not EVAL_JSON_PATH.exists():
        return None
    return json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))


def daftar_citra_lokal() -> List[Dict[str, Any]]:
    """Mendaftar semua berkas GeoTIFF (.tif/.tiff) di dataset/citra_satelit dan input_citra."""
    hasil: List[Dict[str, Any]] = []
    sumber_dirs = [
        ("dataset/citra_satelit", DATASET_CITRA_DIR),
        ("input_citra", INPUT_CITRA_DIR),
    ]
    for label_sumber, folder in sumber_dirs:
        if not folder.exists():
            continue
        for pola in ("*.tif", "*.tiff"):
            for path in sorted(folder.glob(pola)):
                hasil.append(
                    {
                        "label": f"[{label_sumber}] {path.name}",
                        "sumber": label_sumber,
                        "nama": path.name,
                        "ukuran_mb": round(path.stat().st_size / (1024 * 1024), 2),
                        "path": path,
                    }
                )
    return hasil


def _bersihkan_nama_file(nama: str) -> str:
    """Menyaring karakter aman agar nama file unggahan tidak bermasalah di sistem berkas."""
    stem = Path(nama).stem
    suffix = Path(nama).suffix.lower() or ".tif"
    stem_aman = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "citra_upload"
    return f"{stem_aman}{suffix}"


def simpan_upload_geotiff(uploaded_file: Any) -> Path:
    """Menyimpan berkas GeoTIFF unggahan pengguna ke folder terisolasi hasil/streamlit_runs/uploads."""
    STREAMLIT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    nama_aman = _bersihkan_nama_file(uploaded_file.name)
    tujuan = STREAMLIT_UPLOAD_DIR / nama_aman
    tujuan.write_bytes(uploaded_file.getbuffer())
    return tujuan


def jalankan_prediksi_citra(tif_path: Path, bundle: dict) -> Dict[str, Any]:
    """Menjalankan pipeline prediksi lengkap dan mengembalikan ringkasan + path artefak hasil."""
    STREAMLIT_PRED_DIR.mkdir(parents=True, exist_ok=True)
    ringkasan = proses_satu_citra(tif_path, bundle, STREAMLIT_PRED_DIR)
    stem = tif_path.stem
    folder_hasil = STREAMLIT_PRED_DIR / stem
    return {
        "ringkasan": ringkasan,
        "folder": folder_hasil,
        "peta_png": folder_hasil / f"{stem}_peta.png",
        "klasifikasi_tif": folder_hasil / f"{stem}_klasifikasi.tif",
        "ringkasan_json": folder_hasil / f"{stem}_ringkasan.json",
    }


def muat_galeri_hasil(folder_galeri: Path) -> List[Dict[str, Any]]:
    """Membaca daftar hasil prediksi yang sudah tersimpan di folder hasil."""
    if not folder_galeri.exists():
        return []

    items: List[Dict[str, Any]] = []
    ringkasan_semua = folder_galeri / "ringkasan_semua.json"
    if ringkasan_semua.exists():
        data = json.loads(ringkasan_semua.read_text(encoding="utf-8"))
        for entry in data.get("hasil", []):
            stem = Path(entry["berkas"]).stem
            sub = folder_galeri / stem
            items.append(
                {
                    "stem": stem,
                    "ringkasan": entry,
                    "peta_png": sub / f"{stem}_peta.png",
                    "klasifikasi_tif": sub / f"{stem}_klasifikasi.tif",
                    "ringkasan_json": sub / f"{stem}_ringkasan.json",
                }
            )
        return items

    for sub in sorted(p for p in folder_galeri.iterdir() if p.is_dir()):
        json_path = sub / f"{sub.name}_ringkasan.json"
        if not json_path.exists():
            continue
        entry = json.loads(json_path.read_text(encoding="utf-8"))
        items.append(
            {
                "stem": sub.name,
                "ringkasan": entry,
                "peta_png": sub / f"{sub.name}_peta.png",
                "klasifikasi_tif": sub / f"{sub.name}_klasifikasi.tif",
                "ringkasan_json": json_path,
            }
        )
    return items
