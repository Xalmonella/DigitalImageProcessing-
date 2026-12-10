# Deteksi Alga/Gulma dan Pemetaan Tutupan Waduk Indonesia Menggunakan Citra Sentinel-2 dan Tekstur GLCM

Tugas Besar Pengolahan Citra Digital (PCD): pemetaan 4 kelas tutupan permukaan perairan waduk di Indonesia (`Air Bersih`, `Air Keruh`, `Alga/Gulma`, dan `Keramba Jaring Apung / KJA`) berbasis citra satelit multispektral **Sentinel-2 Level-2A** (resolusi spasial 10 m) dengan kombinasi indeks spektral tahan kabut dan ekstraksi tekstur orde kedua **GLCM (*Gray-Level Co-occurrence Matrix*)**.

---

## Struktur Proyek

```text
Tubes/
├── src/
│   ├── fitur_pcd.py           # Masking kualitas & sun glint, auto-mask waduk, indeks spektral, dan GLCM 5x5
│   ├── latih_dan_evaluasi.py  # Pelatihan Random Forest (Tanpa GLCM vs Dengan GLCM), Spatial CV, LORO & grafik
│   ├── prediksi_waduk.py      # Pemetaan otomatis folder input_citra/*.tif menjadi peta 4 kelas & luas Hektar
│   └── unduh_sentinel2.py     # Utilitas pengunduhan citra Sentinel-2 L2A (7 band GeoTIFF) via STAC API
├── app.py                     # Entrypoint antarmuka web lokal Streamlit
├── app_ui/                    # Paket modular UI Streamlit (config, services, views)
├── run_app.ps1                # Skrip peluncur cepat Streamlit di Windows PowerShell
├── dataset/
│   ├── citra_satelit/         # 4 citra GeoTIFF 7-band (Cirata 2025 & 2026, Saguling 2025, Jatiluhur 2025)
│   └── sampel_anotasi/        # Poligon sampel 4 kelas format GeoJSON untuk keempat citra
├── input_citra/               # Folder masukan GeoTIFF waduk Indonesia baru untuk diprediksi otomatis
├── hasil/
│   ├── model/                 # Model terlatih (model_deteksi_waduk.joblib) & ringkasan metrik JSON
│   ├── visualisasi_sampel/    # Peta sebaran poligon sampel pada masing-masing citra waduk
│   ├── evaluasi/              # Confusion matrix, perbandingan Tanpa GLCM vs Dengan GLCM, feature importance
│   ├── peta_klasifikasi/      # Peta klasifikasi 4 kelas & estimasi luas (Hektar) 4 citra utama
│   └── uji_waduk_lain/        # Hasil pengujian generalisasi pada 20 citra (10 waduk/danau Indonesia lainnya)
├── gee_waduk_sentinel2.js     # Skrip alternatif pengambilan citra Sentinel-2 via Google Earth Engine
├── notebook_pcd_waduk.ipynb   # Notebook interaktif untuk menjalankan pipeline & menampilkan hasil
└── requirements.txt           # Daftar pustaka Python yang diperlukan
```

---

## Tahapan Pengolahan Citra Digital (PCD)

1. **Prapemrosesan & Masking Kualitas:** Membaca 6 kanal *Surface Reflectance* (`B2, B3, B4, B8, B11, B12`) + `SCL`, menyaring awan/bayangan (*cloud buffer* 20 m), serta menandai silau matahari (*sun glint*) berbasis pantulan SWIR2 (`B12 > 0,025`) dan homogenitas lokal.
2. **Segmentasi Badan Waduk Otomatis (Morfologi Citra):** Memisahkan badan air utama dan hamparan eceng gondok terapung (`MNDWI`, `connected component labeling`, `binary opening`, `hole filling`, dan `dilation`) tanpa memerlukan poligon batas eksternal.
3. **Ekstraksi Fitur Spektral & Tekstur GLCM:**
   * **10 Fitur Spektral:** `NDVI`, `FAI`, `MNDWI`, `NDWI`, `B3-B2`, `B4-B2`, `B8-B11`, `B3`, `B4`, `B8`.
   * **6 Fitur Tekstur Spasial (`B8` 10 m, jendela `5×5` piksel / `50×50 m`):** `GLCM Contrast`, `GLCM Dissimilarity`, `GLCM Homogeneity`, `std_quant_B8`, `local_std_raw_B8`, dan `local_range_raw_B8`.
4. **Klasifikasi & Evaluasi:** Menggunakan *Random Forest Classifier* dengan augmentasi fisik data latih (rotasi/pencerminan `5×5` dan simulasi variasi kabut tipis), dievaluasi melalui *4-Fold Spatial Cross-Validation* berbasis poligon independen serta uji lintas waduk (*Leave-One-Reservoir-Out*).

---

## Instalasi & Cara Menjalankan

Pastikan Python 3.12+ sudah terpasang, lalu instal dependensi:

```powershell
pip install -r requirements.txt
```

### 1. Pelatihan Model & Evaluasi (Tanpa GLCM vs Dengan GLCM)
```powershell
python -m src.latih_dan_evaluasi
```
Menghasilkan model terlatih di `hasil/model/`, peta sebaran sampel di `hasil/visualisasi_sampel/`, serta grafik evaluasi di `hasil/evaluasi/`.

### 2. Prediksi Otomatis pada Citra Waduk Baru
Letakkan file GeoTIFF Sentinel-2 (minimal 6 band: `B2, B3, B4, B8, B11, B12`, opsional `SCL`) ke dalam folder `input_citra/`, lalu jalankan:
```powershell
python -m src.prediksi_waduk
```
Atau jalankan pada folder tertentu:
```powershell
python -m src.prediksi_waduk --input dataset/citra_satelit --output hasil/peta_klasifikasi
```

### 3. Mengunduh Citra Waduk Indonesia Tambahan (Opsional)
```powershell
python -m src.unduh_sentinel2 --nama jatigede --bbox 108.05 -6.95 108.15 -6.85 --mulai 2026-01-01 --akhir 2026-10-31
```

### 4. Menjalankan Antarmuka Uji Coba Lokal (Streamlit)
```powershell
.\run_app.ps1
```
Atau jalankan langsung dari virtual environment Windows (`venv`):
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```
Aplikasi dapat diakses di `http://localhost:8501` untuk menguji prediksi GeoTIFF lokal/unggulan, menelusuri galeri hasil, melihat metrik evaluasi model, dan mengunduh citra Sentinel-2 baru. Panduan lengkap arsitektur, manajemen berkas, dan cara pakai tiap halaman tersedia di [`STREAMLIT_README.md`](STREAMLIT_README.md).
