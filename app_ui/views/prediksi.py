"""Halaman Prediksi Interaktif: uji citra lokal atau unggah GeoTIFF Sentinel-2 baru."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from app_ui.config import NAMA_KELAS
from app_ui.services import (
    daftar_citra_lokal,
    jalankan_prediksi_citra,
    muat_model,
    simpan_upload_geotiff,
)


def _tampilkan_hasil(hasil: Dict[str, Any], durasi_detik: Optional[float] = None) -> None:
    """Menampilkan metrik luas, visualisasi 3 panel, tabel kelas, dan tombol unduh."""
    ringkasan = hasil["ringkasan"]
    kelas = ringkasan["kelas"]

    st.subheader(f"Hasil Klasifikasi: `{ringkasan['berkas']}`")
    if durasi_detik is not None:
        st.caption(
            f"Selesai dalam {durasi_detik:.2f} detik • Ukuran raster: "
            f"{ringkasan['ukuran_piksel'][0]} × {ringkasan['ukuran_piksel'][1]} piksel • "
            f"Konversi DN otomatis: {'Ya' if ringkasan['konversi_dn_otomatis'] else 'Tidak'}"
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Luas Domain Waduk", f"{ringkasan['luas_domain_waduk_ha']:,.2f} Ha")
    c2.metric("Luas Terklasifikasi", f"{ringkasan['luas_terklasifikasi_ha']:,.2f} Ha")
    c3.metric(
        "Alga / Gulma",
        f"{kelas['2']['luas_ha']:,.2f} Ha",
        f"{kelas['2']['persen']:.1f}%",
    )
    c4.metric("Sun Glint (Disaring)", f"{ringkasan['luas_sun_glint_ha']:,.2f} Ha")

    peta_png: Path = hasil["peta_png"]
    if peta_png.exists():
        st.image(
            str(peta_png),
            caption="Visualisasi 3 Panel: RGB | Auto-Mask Waduk | Klasifikasi 4 Kelas",
            width="stretch",
        )

    rows = []
    for cid in ("0", "1", "2", "3"):
        item = kelas[cid]
        rows.append(
            {
                "ID": int(cid),
                "Kelas Tutupan": item["nama"],
                "Jumlah Piksel": item["piksel"],
                "Luas (Ha)": item["luas_ha"],
                "Persentase (%)": item["persen"],
            }
        )
    df = pd.DataFrame(rows)

    col_tbl, col_chart = st.columns([1.2, 1.0])
    with col_tbl:
        st.markdown("#### Ringkasan Luas per Kelas")
        st.dataframe(df, width="stretch", hide_index=True)
    with col_chart:
        st.markdown("#### Distribusi Luas (Hektar)")
        st.bar_chart(df.set_index("Kelas Tutupan")["Luas (Ha)"])

    st.markdown("#### Unduh Artefak Hasil")
    dl1, dl2, dl3 = st.columns(3)
    if peta_png.exists():
        dl1.download_button(
            label="Unduh Peta PNG",
            data=peta_png.read_bytes(),
            file_name=peta_png.name,
            mime="image/png",
            width="stretch",
        )
    tif_path: Path = hasil["klasifikasi_tif"]
    if tif_path.exists():
        dl2.download_button(
            label="Unduh Klasifikasi GeoTIFF",
            data=tif_path.read_bytes(),
            file_name=tif_path.name,
            mime="image/tiff",
            width="stretch",
        )
    dl3.download_button(
        label="Unduh Ringkasan JSON",
        data=json.dumps(ringkasan, indent=2, ensure_ascii=False),
        file_name=f"{Path(ringkasan['berkas']).stem}_ringkasan.json",
        mime="application/json",
        width="stretch",
    )


def render_prediksi() -> None:
    st.title("Prediksi Interaktif Citra Waduk")
    st.caption(
        "Uji model Random Forest + GLCM secara lokal pada citra GeoTIFF Sentinel-2 "
        "(minimal 6 band: B2, B3, B4, B8, B11, B12; opsional band ke-7 SCL)."
    )

    bundle, err = muat_model()
    if err or bundle is None:
        st.error(err or "Model tidak tersedia.")
        return

    mode = st.segmented_control(
        "Pilih sumber citra GeoTIFF:",
        options=["Citra Lokal di Repositori", "Unggah GeoTIFF Baru (.tif)"],
        default="Citra Lokal di Repositori",
    ) or "Citra Lokal di Repositori"

    target_path: Optional[Path] = None

    if mode == "Citra Lokal di Repositori":
        daftar = daftar_citra_lokal()
        if not daftar:
            st.warning(
                "Tidak ditemukan file `.tif` di `dataset/citra_satelit/` maupun `input_citra/`. "
                "Unggah file baru atau unduh melalui menu **Unduh Citra Sentinel-2**."
            )
            return

        pilihan = st.selectbox(
            "Pilih berkas GeoTIFF untuk diuji:",
            options=daftar,
            format_func=lambda item: f"{item['label']} ({item['ukuran_mb']} MB)",
        )
        target_path = pilihan["path"]
        st.caption(f"Lokasi berkas: `{target_path}`")
    else:
        uploaded = st.file_uploader(
            "Unggah citra Sentinel-2 multiband GeoTIFF (.tif / .tiff)",
            type=["tif", "tiff"],
            help="Berkas disimpan sementara di folder terisolasi `hasil/streamlit_runs/uploads/`.",
        )
        if uploaded is not None:
            st.caption(f"Berkas terpilih: `{uploaded.name}` ({uploaded.size / (1024 * 1024):.2f} MB)")

    jalankan = st.button("Jalankan Prediksi RF + GLCM", type="primary", width="content")

    if jalankan:
        if mode == "Unggah GeoTIFF Baru (.tif)":
            if uploaded is None:
                st.warning("Silakan unggah berkas `.tif` terlebih dahulu.")
                return
            target_path = simpan_upload_geotiff(uploaded)

        if target_path is None or not target_path.exists():
            st.error("Berkas citra tidak ditemukan.")
            return

        t0 = time.perf_counter()
        try:
            with st.spinner(f"Memproses `{target_path.name}` (masking, auto-mask, GLCM 5×5, klasifikasi RF)..."):
                hasil = jalankan_prediksi_citra(target_path, bundle)
            durasi = time.perf_counter() - t0
            st.session_state["prediksi_terakhir"] = hasil
            st.session_state["prediksi_durasi"] = durasi
            st.success(f"Prediksi selesai! Artefak tersimpan di `{hasil['folder']}`.")
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memproses citra: {exc}")
            return

    if "prediksi_terakhir" in st.session_state:
        st.divider()
        _tampilkan_hasil(
            st.session_state["prediksi_terakhir"],
            st.session_state.get("prediksi_durasi"),
        )
