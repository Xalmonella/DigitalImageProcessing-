"""Halaman Beranda: ringkasan proyek, status artefak, dan panduan pengujian lokal."""

from __future__ import annotations

import streamlit as st

from app_ui.config import (
    DATASET_CITRA_DIR,
    INPUT_CITRA_DIR,
    MODEL_PATH,
    NAMA_KELAS,
    PETA_UTAMA_DIR,
    UJI_LAIN_DIR,
    WARNA_KELAS_HEX,
)
from app_ui.services import daftar_citra_lokal, muat_evaluasi, muat_galeri_hasil


def render_beranda() -> None:
    st.title("Deteksi Alga/Gulma & Pemetaan Tutupan Waduk Indonesia")
    st.caption(
        "Aplikasi pengujian lokal berbasis Streamlit untuk pipeline Pengolahan Citra Digital (PCD) "
        "Sentinel-2 Level-2A (10 m) dengan Indeks Spektral + Tekstur GLCM + Random Forest."
    )

    citra_lokal = daftar_citra_lokal()
    galeri_utama = muat_galeri_hasil(PETA_UTAMA_DIR)
    galeri_lain = muat_galeri_hasil(UJI_LAIN_DIR)
    eval_data = muat_evaluasi()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status Model", "Siap" if MODEL_PATH.exists() else "Belum Ada")
    col2.metric("Citra Lokal Siap Uji", f"{len(citra_lokal)} file")
    col3.metric("Galeri Hasil Tersimpan", f"{len(galeri_utama) + len(galeri_lain)} citra")
    if eval_data and "cv_dengan_glcm" in eval_data:
        col4.metric("Macro-F1 (Spatial CV)", f"{eval_data['cv_dengan_glcm']['macro_f1']:.4f}")
    else:
        col4.metric("Macro-F1 (Spatial CV)", "-")

    st.divider()

    kiri, kanan = st.columns([1.2, 1.0])
    with kiri:
        st.subheader("Tahapan Pipeline PCD")
        st.markdown(
            """
            1. **Prapemrosesan & Masking Kualitas** — Membaca 6 kanal *Surface Reflectance* (`B2, B3, B4, B8, B11, B12`) + `SCL`, menyaring awan/bayangan (*buffer* 20 m), serta mendeteksi *sun glint* berbasis pantulan SWIR2 (`B12 > 0,025`).
            2. **Segmentasi Badan Waduk Otomatis** — Morfologi citra (`MNDWI`, *connected components*, *binary opening*, *hole filling*, *dilation*) tanpa poligon batas manual.
            3. **Ekstraksi 16 Fitur** — 10 fitur spektral tahan kabut (`NDVI`, `FAI`, `MNDWI`, `NDWI`, selisih kanal) + 6 fitur tekstur spasial GLCM `5×5` pada kanal `B8` (10 m).
            4. **Klasifikasi Random Forest** — Memetakan 4 kelas tutupan permukaan air serta menghitung estimasi luas (Hektar & persentase).
            """
        )

    with kanan:
        st.subheader("Legenda 4 Kelas Tutupan")
        warna_badge = {0: "blue", 1: "orange", 2: "green", 3: "violet"}
        deskripsi_kelas = {
            0: "Perairan bersih / jernih dengan reflektansi NIR rendah",
            1: "Perairan keruh / tersuspensi sedimen",
            2: "Hamparan alga, fitoplankton, atau eceng gondok terapung",
            3: "Struktur keramba jaring apung bertekstur tinggi (GLCM)",
        }
        with st.container(border=True):
            for cid in (0, 1, 2, 3):
                st.badge(f"Kelas {cid} — {NAMA_KELAS[cid]} ({WARNA_KELAS_HEX[cid]})", color=warna_badge[cid])
                st.caption(deskripsi_kelas[cid])
            st.badge(f"Kelas 99 — Tidak Teramati / Awan / Sun Glint ({WARNA_KELAS_HEX[99]})", color="gray")
            st.caption("Piksel di luar badan waduk, tertutup awan/bayangan, atau terkena silau matahari.")

    st.divider()
    st.subheader("Alur Pengujian Lokal yang Disarankan")
    st.info(
        f"- **Prediksi Interaktif:** Uji langsung citra dari `{DATASET_CITRA_DIR.name}/`, `{INPUT_CITRA_DIR.name}/`, "
        "atau unggah file GeoTIFF Sentinel-2 (`.tif`) baru.\n"
        "- **Galeri Hasil:** Jelajahi hasil prediksi yang sudah dihitung sebelumnya (4 citra utama + 20 citra uji waduk lain).\n"
        "- **Evaluasi Model:** Tinjau metrik *Spatial CV*, *LORO*, *Confusion Matrix*, dan *Feature Importance*.\n"
        "- **Unduh Citra Sentinel-2:** Unduh citra waduk Indonesia baru via AWS Earth Search STAC API langsung ke `input_citra/`."
    )
