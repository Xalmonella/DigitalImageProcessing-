# Panduan Aplikasi Lokal Streamlit — Deteksi Alga/Gulma Waduk Indonesia

Dokumen ini menjelaskan arsitektur, manajemen berkas, cara menjalankan secara lokal di Windows, serta panduan penggunaan setiap halaman pada antarmuka **Streamlit** untuk pengujian repositori Pengolahan Citra Digital (PCD) Sentinel-2 + GLCM + Random Forest.

---

## 1. Struktur & Manajemen Berkas

Implementasi Streamlit dipisahkan secara modular dari inti pipeline PCD (`src/`) agar repositori tetap bersih, mudah dirawat, dan hasil pengujian lokal tidak mencemari data latih maupun folder utama.

```text
DigitalImageProcessing-/
├── app.py                       # Entrypoint utama Streamlit (st.navigation + st.Page)
├── app_ui/                      # Paket UI modular
│   ├── __init__.py
│   ├── config.py                # Path terpusat, konstanta kelas, preset BBOX 10 waduk Indonesia
│   ├── services.py              # Cache model (@st.cache_resource), pemindaian file, runner prediksi
│   └── views/                   # 5 halaman terpisah
│       ├── beranda.py           # Ringkasan proyek, status artefak, legenda 4 kelas
│       ├── prediksi.py          # Pengujian interaktif (pilih lokal / unggah .tif baru)
│       ├── galeri_hasil.py      # Penelusuran hasil tersimpan (4 citra utama & 20 uji waduk lain)
│       ├── evaluasi_model.py    # Spatial CV, LORO, confusion matrix, feature importance, sampel
│       └── unduh_citra.py       # Pencarian & pengunduhan Sentinel-2 L2A via STAC API
├── .streamlit/
│   └── config.toml              # Tema warna, batas unggah 500 MB (GeoTIFF), nonaktifkan telemetri
├── run_app.ps1                  # Skrip peluncur 1-klik untuk Windows PowerShell
├── venv/                        # Virtual environment lokal Windows (terisolasi dari .venv/ Linux)
└── hasil/
    └── streamlit_runs/          # Folder khusus hasil uji lokal Streamlit (diabaikan oleh .gitignore)
        ├── uploads/             # Berkas GeoTIFF yang diunggah pengguna lewat browser
        └── prediksi/            # Peta PNG, GeoTIFF klasifikasi, & ringkasan JSON hasil uji lokal
```

---

## 2. Persiapan & Cara Menjalankan Secara Lokal (Windows)

### Opsi A — Peluncur Cepat (Direkomendasikan)
Jalankan dari PowerShell di folder utama repositori:

```powershell
.\run_app.ps1
```

Skrip ini otomatis menggunakan `venv\Scripts\python.exe` (atau membuatnya jika belum ada) dan membuka aplikasi di **`http://localhost:8501`**.

### Opsi B — Jalankan Manual via `venv`
1. Jika belum membuat virtual environment Windows:
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Jalankan Streamlit:
   ```powershell
   .\venv\Scripts\python.exe -m streamlit run app.py
   ```
3. Buka browser ke **`http://localhost:8501`**.

> **Catatan Lingkungan:**
> - Model terlatih `hasil/model/model_deteksi_waduk.joblib` disimpan menggunakan `scikit-learn 1.9.1`. Oleh karena itu `requirements.txt` membatasi `scikit-learn>=1.6,<1.10` agar pemuatan model berjalan mulus tanpa galat unpickle.
> - Folder `.venv/` bawaan (jika berasal dari Linux/WSL) tidak disentuh; Windows memakai folder `venv/` tersendiri.

---

## 3. Panduan Penerapan Tiap Halaman

### 1) Beranda (`/beranda`)
- Menampilkan status ketersediaan model (`hasil/model/model_deteksi_waduk.joblib`), jumlah citra lokal yang siap diuji, jumlah galeri hasil tersimpan, dan nilai `Macro-F1` dari evaluasi *Spatial CV*.
- Menyediakan ringkasan tahapan pipeline PCD (prapemrosesan, auto-mask, 16 fitur spektral+GLCM, Random Forest) serta legenda 4 kelas tutupan (`Air Bersih`, `Air Keruh`, `Alga/Gulma`, `Keramba (KJA)`) + kelas `99` (*Tidak Teramati / Awan / Sun Glint*).

### 2) Prediksi Interaktif (`/prediksi`)
Halaman utama untuk menguji model secara langsung di komputer lokal:
1. Pilih sumber citra menggunakan kontrol segmen:
   - **Citra Lokal di Repositori:** Memilih langsung file `.tif` dari `dataset/citra_satelit/` atau `input_citra/`.
   - **Unggah GeoTIFF Baru (`.tif`):** Mengunggah file Sentinel-2 dari komputer (maksimal 500 MB sesuai `.streamlit/config.toml`). Berkas disimpan aman ke `hasil/streamlit_runs/uploads/`.
2. Klik **Jalankan Prediksi RF + GLCM**.
3. Aplikasi menjalankan `src.prediksi_waduk.proses_satu_citra(...)` yang mencakup:
   - Kalibrasi otomatis DN (`0–10000`) ke *Surface Reflectance* bila diperlukan.
   - Masking awan/bayangan (`SCL` + buffer 20 m) dan deteksi *sun glint*.
   - Segmentasi badan waduk otomatis (*auto-mask*).
   - Ekstraksi 10 fitur spektral + 6 fitur tekstur GLCM `5×5` secara *tiled* (`128×128`).
4. Hasil yang ditampilkan:
   - Metrik utama: Luas Domain Waduk (Ha), Luas Terklasifikasi (Ha), Luas & Persentase Alga/Gulma, serta Luas Sun Glint.
   - Visualisasi 3 panel: **RGB Sentinel-2 | Auto-Mask Waduk | Peta Klasifikasi 4 Kelas**.
   - Tabel dan grafik batang distribusi luas per kelas.
   - Tombol unduh langsung untuk **Peta PNG**, **GeoTIFF Klasifikasi (2 band)**, dan **Ringkasan JSON**.

### 3) Galeri Hasil (`/galeri`)
- Menelusuri hasil prediksi yang sudah pernah dijalankan tanpa perlu menghitung ulang:
  - **4 Citra Utama** (`hasil/peta_klasifikasi/`)
  - **20 Citra Uji Generalisasi — 10 Waduk/Danau Indonesia Lainnya** (`hasil/uji_waduk_lain/`)
  - **Hasil Sesi Uji Lokal Streamlit** (`hasil/streamlit_runs/prediksi/`)
- Dilengkapi kotak pencarian/filter berdasarkan nama waduk serta tampilan detail peta & statistik per citra.

### 4) Evaluasi Model (`/evaluasi`)
- Menampilkan ringkasan dari `hasil/model/ringkasan_evaluasi.json` dan grafik di `hasil/evaluasi/` serta `hasil/visualisasi_sampel/`:
  - **Tab Metrik CV & LORO:** Perbandingan 4 konfigurasi *Spatial CV* (dengan/tanpa augmentasi & GLCM), *Confusion Matrix 4×4*, uji lintas waduk (*Leave-One-Reservoir-Out*), dan grafik *Feature Importance* 16 fitur.
  - **Tab Grafik Evaluasi:** Menampilkan gambar perbandingan GLCM vs Non-GLCM, confusion matrix, dan feature importance.
  - **Tab Sebaran Poligon Sampel:** Menampilkan peta lokasi poligon sampel anotasi pada Cirata, Saguling, dan Jatiluhur.

### 5) Unduh Citra Sentinel-2 (`/unduh`)
- Memungkinkan pengunduhan citra Sentinel-2 L2A (7 band: `B2, B3, B4, B8, B11, B12, SCL`) langsung dari **AWS Earth Search STAC API** tanpa perlu menulis perintah CLI.
- Tersedia **10 preset waduk/danau Indonesia** (Cirata, Saguling, Jatiluhur, Jatigede, Gajah Mungkur, Rawa Pening, Wadaslintang, Sutami, Bilibili, Singkarak) atau koordinat BBOX manual (`West, South, East, North`).
- File yang berhasil diunduh otomatis masuk ke `input_citra/` sehingga bisa langsung diuji di halaman **Prediksi Interaktif**.

---

## 4. Syarat Input GeoTIFF & Pemecahan Masalah

| Masalah | Penyebab | Solusi |
| :--- | :--- | :--- |
| Error `hanya memiliki X band` | Berkas `.tif` bukan 6/7 band Sentinel-2 | Pastikan urutan band minimal `[B2, B3, B4, B8, B11, B12]` (opsional band ke-7 `SCL`). |
| Error `TypeError: Tree.__cinit__` saat memuat model | Versi `scikit-learn` >= 1.10 tidak kompatibel dengan pickle 1.9.1 | Pastikan instalasi memakai `scikit-learn==1.9.1` (`pip install -r requirements.txt`). |
| Model belum ditemukan | File `hasil/model/model_deteksi_waduk.joblib` belum ada | Jalankan pelatihan terlebih dahulu: `.\venv\Scripts\python.exe -m src.latih_dan_evaluasi`. |
| Gagal unduh di menu STAC API | Tidak ada koneksi internet atau scene terpotong batas tile | Cek koneksi internet, lalu pilih kandidat scene lain pada dropdown hasil pencarian. |
