"""Entrypoint utama aplikasi Streamlit lokal untuk Deteksi Alga/Gulma Waduk Indonesia.

Jalankan secara lokal dari folder utama repositori:
    .\\run_app.ps1
    atau
    .\\venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from app_ui.config import MODEL_PATH
from app_ui.views.beranda import render_beranda
from app_ui.views.evaluasi_model import render_evaluasi_model
from app_ui.views.galeri_hasil import render_galeri_hasil
from app_ui.views.prediksi import render_prediksi
from app_ui.views.unduh_citra import render_unduh_citra

st.set_page_config(
    page_icon=":material/satellite_alt:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(
        render_beranda,
        title="Beranda",
        icon=":material/home:",
        url_path="beranda",
        default=True,
        help="Ringkasan proyek, status model/dataset, legenda 4 kelas, dan panduan alur pengujian lokal.",
    ),
    st.Page(
        render_prediksi,
        title="Prediksi Interaktif",
        icon=":material/analytics:",
        url_path="prediksi",
        help="Uji model Random Forest + GLCM pada citra GeoTIFF lokal atau unggah berkas .tif baru.",
    ),
    st.Page(
        render_galeri_hasil,
        title="Galeri Hasil",
        icon=":material/photo_library:",
        url_path="galeri",
        help="Telusuri peta klasifikasi dan statistik luas dari 4 citra utama, 20 citra uji waduk lain, dan sesi lokal.",
    ),
    st.Page(
        render_evaluasi_model,
        title="Evaluasi Model",
        icon=":material/monitoring:",
        url_path="evaluasi",
        help="Tinjau metrik Spatial CV, LORO, confusion matrix, feature importance, dan sebaran poligon sampel.",
    ),
    st.Page(
        render_unduh_citra,
        title="Unduh Citra Sentinel-2",
        icon=":material/cloud_download:",
        url_path="unduh",
        help="Cari dan unduh citra Sentinel-2 L2A 7-band via AWS Earth Search STAC API langsung ke input_citra/.",
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.divider()
    if MODEL_PATH.exists():
        st.success("Model RF + GLCM: Tersedia", icon=":material/check_circle:")
    else:
        st.error("Model belum dilatih", icon=":material/error:")
    st.caption("Output uji lokal tersimpan rapi di `hasil/streamlit_runs/`.")

page.run()
