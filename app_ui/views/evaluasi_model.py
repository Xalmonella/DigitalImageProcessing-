"""Halaman Evaluasi Model: Spatial CV, LORO, Confusion Matrix, Feature Importance, dan Sampel."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_ui.config import EVAL_IMG_DIR, NAMA_KELAS, SAMPEL_IMG_DIR
from app_ui.services import muat_evaluasi


def _fmt_fp(m: dict, key_str: str, key_mean: str, key_total: str) -> str:
    if key_str in m:
        return str(m[key_str])
    if key_mean in m and key_total in m:
        return f"{m[key_mean]:.2f}/{m[key_total]}"
    return "-"


def _render_cm(cm: list[list[int]], judul: str) -> None:
    label_kelas = [NAMA_KELAS[i] for i in (0, 1, 2, 3)]
    df_cm = pd.DataFrame(
        cm,
        index=[f"Aktual: {lbl}" for lbl in label_kelas],
        columns=[f"Pred: {lbl}" for lbl in label_kelas],
    )
    st.markdown(f"**{judul}**")
    st.dataframe(df_cm, width="stretch")


def render_evaluasi_model() -> None:
    st.title("Evaluasi Model & Visualisasi Sampel")
    st.caption("Ringkasan eksperimen 4-Fold Spatial CV (Tanpa GLCM vs Dengan GLCM), LORO, dan Feature Importance.")

    data = muat_evaluasi()
    if not data:
        st.warning(
            "File `hasil/model/ringkasan_evaluasi.json` belum tersedia. "
            "Jalankan `python -m src.latih_dan_evaluasi` terlebih dahulu."
        )
        return

    tab_metrik, tab_grafik, tab_sampel = st.tabs(
        ["Metrik CV & LORO", "Grafik Evaluasi", "Sebaran Poligon Sampel"]
    )

    with tab_metrik:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Piksel Sampel Asli", f"{data['total_piksel_asli']:,}")
        c2.metric("Piksel Latih (+Augmentasi)", f"{data['total_piksel_latih_teraugmentasi']:,}")
        c3.metric("Macro-F1 (Dengan GLCM)", f"{data['cv_dengan_glcm']['macro_f1']:.4f}")
        c4.metric("F1 Alga/Gulma (Dengan GLCM)", f"{data['cv_dengan_glcm']['f1_alga']:.4f}")

        st.subheader("Perbandingan 4-Fold Spatial Cross-Validation")
        skenario = [
            ("Tanpa Aug + Tanpa GLCM", data["cv_tanpa_aug_tanpa_glcm"]),
            ("Tanpa Aug + Dengan GLCM", data["cv_tanpa_aug_dengan_glcm"]),
            ("Dengan Aug + Tanpa GLCM", data["cv_tanpa_glcm"]),
            ("Dengan Aug + Dengan GLCM (Final)", data["cv_dengan_glcm"]),
        ]
        df_cv = pd.DataFrame(
            [
                {
                    "Konfigurasi": nama,
                    "Macro-F1": m["macro_f1"],
                    "Precision Alga": m["precision_alga"],
                    "Recall Alga": m["recall_alga"],
                    "F1 Alga": m["f1_alga"],
                    "Keruh -> Alga": _fmt_fp(m, "keruh_ke_alga", "keruh_ke_alga_mean", "total_keruh"),
                    "KJA -> Alga": _fmt_fp(m, "keramba_ke_alga", "keramba_ke_alga_mean", "total_kja"),
                }
                for nama, m in skenario
            ]
        )
        st.dataframe(df_cv, width="stretch", hide_index=True)

        cm1, cm2 = st.columns(2)
        with cm1:
            _render_cm(data["cv_tanpa_glcm"]["confusion_matrix"], "Confusion Matrix — Tanpa GLCM")
        with cm2:
            _render_cm(data["cv_dengan_glcm"]["confusion_matrix"], "Confusion Matrix — Dengan GLCM (Final)")

        st.subheader("Uji Lintas Waduk (Leave-One-Reservoir-Out / LORO)")
        loro_rows = []
        for mode_label, key in [("Tanpa GLCM", "loro_tanpa_glcm"), ("Dengan GLCM", "loro_dengan_glcm")]:
            for waduk, m in data.get(key, {}).items():
                loro_rows.append(
                    {
                        "Mode": mode_label,
                        "Waduk Uji": waduk,
                        "Sampel": m["jumlah_sampel"],
                        "Macro-F1": m["macro_f1"],
                        "F1 Alga": m["f1_alga"],
                        "Keruh -> Alga": _fmt_fp(m, "keruh_ke_alga", "keruh_ke_alga_mean", "total_keruh"),
                        "KJA -> Alga": _fmt_fp(m, "keramba_ke_alga", "keramba_ke_alga_mean", "total_kja"),
                    }
                )
        if loro_rows:
            st.dataframe(pd.DataFrame(loro_rows), width="stretch", hide_index=True)

        st.subheader("Feature Importance (16 Fitur)")
        fi = data.get("feature_importances", {})
        if fi:
            df_fi = pd.DataFrame(
                [{"Fitur": k, "Importance": v} for k, v in sorted(fi.items(), key=lambda x: x[1], reverse=True)]
            )
            st.bar_chart(df_fi.set_index("Fitur")["Importance"])

    with tab_grafik:
        daftar_grafik = [
            ("Perbandingan Tanpa GLCM vs Dengan GLCM", EVAL_IMG_DIR / "perbandingan_glcm_vs_nonglcm.png"),
            ("Confusion Matrix Perbandingan", EVAL_IMG_DIR / "confusion_matrix_perbandingan.png"),
            ("Feature Importance", EVAL_IMG_DIR / "feature_importance.png"),
        ]
        ada_gambar = False
        for judul, path_img in daftar_grafik:
            if path_img.exists():
                ada_gambar = True
                st.subheader(judul)
                st.image(str(path_img), width="stretch")
        if not ada_gambar:
            st.info(f"Belum ada grafik evaluasi di `{EVAL_IMG_DIR}`.")

    with tab_sampel:
        if SAMPEL_IMG_DIR.exists():
            daftar_png = sorted(SAMPEL_IMG_DIR.glob("*.png"))
            if daftar_png:
                pilihan_png = st.selectbox(
                    "Pilih citra sebaran sampel:",
                    options=daftar_png,
                    format_func=lambda p: p.name,
                )
                st.image(str(pilihan_png), width="stretch")
            else:
                st.info("Belum ada gambar visualisasi sampel.")
        else:
            st.info(f"Folder `{SAMPEL_IMG_DIR}` tidak ditemukan.")
