"""Prediksi otomatis berbasis folder untuk citra GeoTIFF Sentinel-2 waduk Indonesia.

Penggunaan:
    python -m src.prediksi_waduk
    python -m src.prediksi_waduk --input dataset/citra_satelit --output hasil/peta_klasifikasi
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import binary_erosion

from src.fitur_pcd import (
    KODE_TIDAK_TERAMATI,
    NAMA_KELAS,
    WARNA_KELAS_HEX,
    WARNA_KELAS_RGB,
    baca_citra_sentinel2,
    buat_mask_kualitas,
    buat_mask_waduk_otomatis,
    buat_rgb_tampilan,
    deteksi_sun_glint,
    ekstrak_fitur_tile,
)

ROOT = Path(__file__).resolve().parents[1]
PATH_MODEL = ROOT / "hasil/model/model_deteksi_waduk.joblib"


def simpan_geotiff_klasifikasi(path: Path, pred: np.ndarray, mask_waduk: np.ndarray, profile: dict) -> None:
    """Menyimpan hasil klasifikasi 4 kelas dan mask waduk ke format GeoTIFF terkompresi."""
    prof = profile.copy()
    prof.update(count=2, dtype="uint8", nodata=KODE_TIDAK_TERAMATI, compress="lzw")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(pred.astype(np.uint8), 1)
        dst.write(mask_waduk.astype(np.uint8), 2)
        dst.set_band_description(1, "kelas_0bersih_1keruh_2alga_3keramba_99tidak_teramati")
        dst.set_band_description(2, "mask_badan_waduk_otomatis")


def plot_peta_klasifikasi(
    stem: str,
    rgb: np.ndarray,
    mask_waduk: np.ndarray,
    pred: np.ndarray,
    luas_kelas: Dict[str, dict],
    luas_glint_ha: float,
    path_png: Path,
) -> None:
    """Membuat visualisasi 3 panel hasil klasifikasi menggunakan matplotlib."""
    vis_mask = (rgb * 0.28).astype(np.uint8)
    vis_mask[mask_waduk] = rgb[mask_waduk]
    tepi = mask_waduk ^ binary_erosion(mask_waduk, iterations=2)
    vis_mask[tepi] = [255, 220, 0]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), dpi=160)
    axes[0].imshow(rgb)
    axes[0].set_title("1. Citra Satelit RGB (Sentinel-2)", fontsize=10.5, fontweight="bold")
    axes[1].imshow(vis_mask)
    axes[1].set_title("2. Segmentasi Badan Waduk (Auto-Mask)", fontsize=10.5, fontweight="bold")
    axes[2].imshow(WARNA_KELAS_RGB[pred])
    axes[2].set_title("3. Peta Klasifikasi 4 Kelas (RF + GLCM)", fontsize=10.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    legenda = [
        mpatches.Patch(
            color=WARNA_KELAS_HEX[c],
            label=f"{NAMA_KELAS[c]}: {luas_kelas[str(c)]['luas_ha']:,.2f} Ha ({luas_kelas[str(c)]['persen']:.1f}%)",
        )
        for c in (0, 1, 2, 3)
    ]
    catatan_99 = f"Tidak Teramati / Awan / Sun Glint ({luas_glint_ha:,.2f} Ha glint)" if luas_glint_ha > 1.0 else "Tidak Teramati / Awan / Luar Waduk"
    legenda.append(mpatches.Patch(color=WARNA_KELAS_HEX[99], label=catatan_99))

    fig.legend(handles=legenda, loc="lower center", ncol=3, frameon=True, facecolor="white", fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(f"Hasil Deteksi Alga/Gulma & Tutupan Permukaan - {stem}", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    plt.savefig(path_png, bbox_inches="tight")
    plt.close(fig)


def proses_satu_citra(tif_path: Path, bundle: dict, out_dir: Path) -> dict:
    """Menjalankan pipeline lengkap pada satu berkas GeoTIFF waduk."""
    stem = tif_path.stem
    folder_hasil = out_dir / stem
    folder_hasil.mkdir(parents=True, exist_ok=True)

    sr, scl, profile, luas_px_ha, konversi_dn = baca_citra_sentinel2(tif_path)
    mask_q = buat_mask_kualitas(sr, scl)
    mask_glint = deteksi_sun_glint(sr, mask_q)
    mask_waduk = buat_mask_waduk_otomatis(sr, mask_q)

    # Piksel dengan silau matahari (sun glint) ditandai tidak teramati (99) agar tidak dikira KJA
    mask_valid = mask_q & mask_waduk & (~mask_glint)
    model = bundle["model"]
    lo, hi = bundle["glcm_range"]

    h, w = mask_waduk.shape
    pred = np.full((h, w), KODE_TIDAK_TERAMATI, dtype=np.uint8)
    for r in range(0, h, 128):
        for c in range(0, w, 128):
            r1, c1 = min(h, r + 128), min(w, c + 128)
            a, b_idx, d, e = max(0, r - 2), max(0, c - 2), min(h, r1 + 2), min(w, c1 + 2)
            patch = np.s_[a:d, b_idx:e]
            core = np.s_[r - a : r1 - a, c - b_idx : c1 - b_idx]
            fitur, ok = ekstrak_fitur_tile(sr[patch], mask_valid[patch], float(lo), float(hi), core)
            if ok.any():
                pred[r:r1, c:c1][ok] = model.predict(fitur[ok])

    simpan_geotiff_klasifikasi(folder_hasil / f"{stem}_klasifikasi.tif", pred, mask_waduk, profile)

    terklasifikasi = (pred != KODE_TIDAK_TERAMATI) & mask_waduk
    n_valid = int(terklasifikasi.sum())
    luas_kelas = {}
    for cid, cname in NAMA_KELAS.items():
        px = int(((pred == cid) & mask_waduk).sum())
        luas_kelas[str(cid)] = {
            "nama": cname,
            "piksel": px,
            "luas_ha": round(px * luas_px_ha, 2),
            "persen": round(100.0 * px / max(n_valid, 1), 2),
        }

    px_glint = int((mask_glint & mask_waduk).sum())
    luas_glint_ha = round(px_glint * luas_px_ha, 2)
    rgb = buat_rgb_tampilan(sr, mask_q, gamma=0.55)
    plot_peta_klasifikasi(stem, rgb, mask_waduk, pred, luas_kelas, luas_glint_ha, folder_hasil / f"{stem}_peta.png")

    ringkasan = {
        "berkas": tif_path.name,
        "ukuran_piksel": [h, w],
        "luas_per_piksel_ha": luas_px_ha,
        "konversi_dn_otomatis": konversi_dn,
        "luas_domain_waduk_ha": round(int(mask_waduk.sum()) * luas_px_ha, 2),
        "luas_terklasifikasi_ha": round(n_valid * luas_px_ha, 2),
        "luas_sun_glint_ha": luas_glint_ha,
        "kelas": luas_kelas,
    }
    (folder_hasil / f"{stem}_ringkasan.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ringkasan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "input_citra", help="Folder berisi citra GeoTIFF (.tif)")
    parser.add_argument("--output", type=Path, default=ROOT / "hasil/peta_klasifikasi", help="Folder tujuan hasil")
    parser.add_argument("--pola", type=str, default="*.tif", help="Pola pencarian file (default: *.tif)")
    args = parser.parse_args()

    if not PATH_MODEL.exists():
        raise FileNotFoundError(f"Model belum ditemukan di {PATH_MODEL}. Jalankan: python -m src.latih_dan_evaluasi")
    bundle = joblib.load(PATH_MODEL)

    args.input.mkdir(parents=True, exist_ok=True)
    daftar_tif = sorted(args.input.glob(args.pola))
    if not daftar_tif:
        print(f"Tidak ada file {args.pola} di folder {args.input}.")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    semua = []
    for tif in daftar_tif:
        print(f"Memproses {tif.name}...", flush=True)
        res = proses_satu_citra(tif, bundle, args.output)
        semua.append(res)
        k = res["kelas"]
        print(
            f"  -> Bersih: {k['0']['luas_ha']} Ha | Keruh: {k['1']['luas_ha']} Ha | "
            f"Alga: {k['2']['luas_ha']} Ha | KJA: {k['3']['luas_ha']} Ha | Glint: {res['luas_sun_glint_ha']} Ha",
            flush=True,
        )

    (args.output / "ringkasan_semua.json").write_text(
        json.dumps({"jumlah_citra": len(semua), "hasil": semua}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Selesai memproses {len(semua)} citra -> {args.output}")


if __name__ == "__main__":
    main()
