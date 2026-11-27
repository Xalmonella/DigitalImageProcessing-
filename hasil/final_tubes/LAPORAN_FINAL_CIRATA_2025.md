# Laporan Final Klasifikasi Waduk Cirata (5 Mei 2025)

## 1. Ringkasan Dataset & Domain Terverifikasi
- **Domain Final:** Poligon OSM + perluasan *inlet* Sungai Citarum selatan = **571,452 piksel (5,714.52 Ha)**.
- **Sampel Terverifikasi Pengguna (11 Poligon / 2,118 piksel valid):**
  - Air Jernih (`M01, M02`): 494 piksel
  - Air Keruh (`M11, M12, M13 [3x3], M14`): 70 piksel
  - Alga/Gulma (`M05, M06`): 1347 piksel
  - Keramba KJA (`M07, M08, M09`): 207 piksel
  - Dikecualikan (`99`): `M03, M04` (belum pasti dasar/keruh) dan `M10` (PLTS Terapung).

## 2. Evaluasi Spatial Block Cross-Validation (4-Fold Independen per Poligon)

| Model | Macro-F1 (4 Kelas) | Precision Alga | Recall Alga | F1 Alga/Gulma | Keramba → Alga | Keruh → Alga |
|---|---:|---:|---:|---:|---:|---:|
| `RF_B` (Spektral 8 Fitur) | 0.8970 | 0.9918 | 0.9889 | 0.9903 | 11/207 | 0/70 |
| `RF_C` (Spektral + GLCM 12 Fitur) | **0.8921** | **0.9903** | **0.9889** | **0.9896** | **13/207** | **0/70** |

## 3. Estimasi Luas Tutupan Waduk Cirata (5 Mei 2025) — Model `RF_C`

| Kelas | Piksel | Luas (Hektar) | Persentase Air Terklasifikasi |
|---|---:|---:|---:|
| Air Bersih (Relatif Jernih) | 115,684 | **1,156.84 Ha** | 23.67% |
| Air Keruh | 10,635 | **106.35 Ha** | 2.18% |
| Alga/Gulma | 83,715 | **837.15 Ha** | 17.13% |
| Keramba (KJA) | 278,697 | **2,786.97 Ha** | 57.02% |
| PLTS / Awan / Tepi Tak Teramati (`99`) | 82,721 | 827.21 Ha | - |

![Peta Klasifikasi Final Cirata 2025](cirata_20250505_peta_klasifikasi_final.png)
