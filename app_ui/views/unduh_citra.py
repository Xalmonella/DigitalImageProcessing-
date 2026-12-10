"""Halaman Unduh Citra Sentinel-2 L2A via AWS Earth Search STAC API ke folder input_citra/."""

from __future__ import annotations

import datetime as dt

import streamlit as st

from app_ui.config import INPUT_CITRA_DIR, PRESET_WADUK
from src.unduh_sentinel2 import cari_citra_stac, unduh_stack_geotiff


def render_unduh_citra() -> None:
    st.title("Unduh Citra Sentinel-2 L2A (STAC API)")
    st.caption(
        "Cari dan unduh citra satelit Sentinel-2 7-band (`B2, B3, B4, B8, B11, B12, SCL`) "
        "langsung ke folder `input_citra/` untuk diuji di halaman **Prediksi Interaktif**."
    )

    pilihan_preset = st.selectbox(
        "Pilih preset waduk/danau Indonesia (atau ubah koordinat manual di bawah):",
        options=list(PRESET_WADUK.keys()),
    )
    default_w, default_s, default_e, default_n = PRESET_WADUK[pilihan_preset]

    c1, c2, c3, c4 = st.columns(4)
    west = c1.number_input("West (Lon Min)", value=float(default_w), format="%.4f")
    south = c2.number_input("South (Lat Min)", value=float(default_s), format="%.4f")
    east = c3.number_input("East (Lon Max)", value=float(default_e), format="%.4f")
    north = c4.number_input("North (Lat Max)", value=float(default_n), format="%.4f")

    d1, d2, d3 = st.columns(3)
    tgl_mulai = d1.date_input("Tanggal Mulai", value=dt.date(2025, 1, 1))
    tgl_akhir = d2.date_input("Tanggal Akhir", value=dt.date(2026, 10, 31))
    maks_awan = d3.slider("Maksimum Tutupan Awan (%)", min_value=0, max_value=60, value=20)

    nama_awalan = st.text_input(
        "Nama awalan berkas keluaran:",
        value=pilihan_preset.split("(")[0].strip().lower().replace("waduk ", "").replace("danau ", "").replace(" ", "_"),
    )

    if st.button("Cari Kandidat Citra di STAC API", type="primary"):
        bbox = [west, south, east, north]
        try:
            with st.spinner("Menghubungi AWS Earth Search STAC API..."):
                scenes = cari_citra_stac(bbox, tgl_mulai.isoformat(), tgl_akhir.isoformat(), float(maks_awan))
            st.session_state["stac_scenes"] = scenes
            st.session_state["stac_bbox"] = bbox
            if not scenes:
                st.warning("Tidak ditemukan citra Sentinel-2 sesuai kriteria. Coba perluas rentang tanggal atau batas awan.")
            else:
                st.success(f"Ditemukan {len(scenes)} kandidat citra Sentinel-2 (diurutkan dari tutupan awan terendah).")
        except Exception as exc:
            st.error(f"Gagal mengakses STAC API (pastikan koneksi internet aktif): {exc}")

    scenes = st.session_state.get("stac_scenes", [])
    if scenes:
        st.divider()
        pilihan_scene = st.selectbox(
            "Pilih scene untuk diunduh ke `input_citra/`:",
            options=scenes,
            format_func=lambda sc: (
                f"{sc['properties']['datetime'][:10]} | "
                f"Awan: {float(sc['properties'].get('eo:cloud_cover', 0)):.1f}% | "
                f"ID: {sc['id']}"
            ),
        )

        if st.button("Unduh GeoTIFF 7-Band ke input_citra/"):
            tgl = pilihan_scene["properties"]["datetime"][:10].replace("-", "")
            cc = int(round(float(pilihan_scene["properties"].get("eo:cloud_cover", 0))))
            awalan_aman = (nama_awalan.strip() or "waduk").replace(" ", "_")
            target = INPUT_CITRA_DIR / f"{awalan_aman}_{tgl}_cc{cc}.tif"
            try:
                with st.spinner(f"Mengunduh 7 band ke `{target.name}` (mungkin perlu 15–60 detik)..."):
                    ok = unduh_stack_geotiff(pilihan_scene, st.session_state["stac_bbox"], target)
                if ok:
                    st.success(f"Berhasil diunduh ke `{target}`! Sekarang Anda dapat mengujinya di menu **Prediksi Interaktif**.")
                else:
                    st.warning("Scene ini terpotong batas tile Sentinel-2 (<80% cakupan). Pilih scene lain dari daftar.")
            except Exception as exc:
                st.error(f"Gagal mengunduh citra: {exc}")
