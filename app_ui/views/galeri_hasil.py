"""Halaman Galeri Hasil: jelajahi hasil klasifikasi yang sudah tersimpan di folder hasil/."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_ui.config import PETA_UTAMA_DIR, STREAMLIT_PRED_DIR, UJI_LAIN_DIR
from app_ui.services import muat_galeri_hasil


def render_galeri_hasil() -> None:
    st.title("Galeri Hasil Klasifikasi Waduk")
    st.caption("Jelajahi peta klasifikasi & statistik luas yang sudah dihitung sebelumnya di folder `hasil/`.")

    pilihan_sumber = st.selectbox(
        "Pilih koleksi hasil:",
        options=[
            ("4 Citra Utama (Cirata, Saguling, Jatiluhur)", PETA_UTAMA_DIR),
            ("Uji Generalisasi 10 Waduk/Danau Indonesia Lainnya (20 Citra)", UJI_LAIN_DIR),
            ("Hasil Sesi Uji Lokal Streamlit", STREAMLIT_PRED_DIR),
        ],
        format_func=lambda item: item[0],
    )

    label_koleksi, folder = pilihan_sumber
    items = muat_galeri_hasil(folder)

    if not items:
        st.info(f"Belum ada hasil tersimpan di `{folder}`.")
        return

    # Tabel ringkasan seluruh citra pada koleksi terpilih
    rows = []
    for item in items:
        r = item["ringkasan"]
        k = r["kelas"]
        rows.append(
            {
                "Berkas": r["berkas"],
                "Domain Waduk (Ha)": r["luas_domain_waduk_ha"],
                "Air Bersih (Ha)": k["0"]["luas_ha"],
                "Air Keruh (Ha)": k["1"]["luas_ha"],
                "Alga/Gulma (Ha)": k["2"]["luas_ha"],
                "Alga (%)": k["2"]["persen"],
                "KJA (Ha)": k["3"]["luas_ha"],
                "Sun Glint (Ha)": r["luas_sun_glint_ha"],
            }
        )
    df_all = pd.DataFrame(rows)

    kata_kunci = st.text_input("Filter nama waduk / berkas:", placeholder="misal: cirata, rawapening, bilibili...")
    if kata_kunci.strip():
        q = kata_kunci.strip().lower()
        items = [it for it in items if q in it["stem"].lower()]
        df_all = df_all[df_all["Berkas"].str.lower().str.contains(q, na=False)]

    st.subheader(f"Ringkasan Koleksi: {label_koleksi} ({len(items)} citra)")
    st.dataframe(df_all, width="stretch", hide_index=True)

    if not items:
        st.warning("Tidak ada citra yang cocok dengan filter.")
        return

    st.divider()
    terpilih = st.selectbox(
        "Lihat detail peta klasifikasi:",
        options=items,
        format_func=lambda it: it["ringkasan"]["berkas"],
    )

    r = terpilih["ringkasan"]
    k = r["kelas"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Domain Waduk", f"{r['luas_domain_waduk_ha']:,.2f} Ha")
    c2.metric("Air Bersih", f"{k['0']['luas_ha']:,.2f} Ha", f"{k['0']['persen']:.1f}%")
    c3.metric("Alga / Gulma", f"{k['2']['luas_ha']:,.2f} Ha", f"{k['2']['persen']:.1f}%")
    c4.metric("Keramba (KJA)", f"{k['3']['luas_ha']:,.2f} Ha", f"{k['3']['persen']:.1f}%")

    if terpilih["peta_png"].exists():
        st.image(str(terpilih["peta_png"]), width="stretch")
    else:
        st.warning(f"Gambar PNG tidak ditemukan di `{terpilih['peta_png']}`.")
