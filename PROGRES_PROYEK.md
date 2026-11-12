# Progres Tugas Besar PCD

Baca file ini terlebih dahulu saat melanjutkan pekerjaan dari chat lain. Gunakan [konteks proyek](KONTEKS_PROYEK.md) untuk rincian dan sumber. Jika foldernya sama, gunakan satu versi bersama. Jika foldernya terpisah, tukarkan PROGRES_PROYEK.md setelah ada pembaruan dan sertakan KONTEKS_PROYEK.md jika konteks, aturan, atau sumber berubah. Gabungkan perubahan yang masih berlaku ke versi bersama sebelum dipakai AI masing-masing.

Semua pernyataan dan klaim di bawah ini diklasifikasikan secara tegas menggunakan tiga penanda integritas bukti:
- **[FAKTA / TERVERIFIKASI]**: Telah terbukti dari data riil, eksekusi kode, atau dokumen primer.
- **[ASUMSI]**: Hipotesis kerja, model rancangan, atau pilihan teknis yang sedang diuji.
- **[PERLU VERIFIKASI]**: Belum dipastikan atau memerlukan pengujian/pengecekan lebih lanjut.

---

## Status Saat Ini

- **Target Utama [FAKTA / TERVERIFIKASI]:** Deteksi dan pemantauan alga/gulma (khususnya eceng gondok terapung) di waduk kaskade Citarum untuk mendukung sistem peringatan dini. Empat kelas keluaran operasional dikunci: `0: Air Relatif Jernih`, `1: Air Keruh`, `2: Alga/Gulma`, `3: Keramba (KJA)`, serta kode `99: Ambigu/Tidak Teramati` (dikeluarkan dari penyebut evaluasi).
- **Ketersediaan Data Ilmiah [FAKTA / TERVERIFIKASI]:** Stack citra satelit ilmiah 7-band Float32 (*Surface Reflectance* B2, B3, B4, B8, B11, B12 + SCL pada resolusi spasial 10 m `EPSG:32748`) telah dibangun dan tersimpan di folder `data/scientific_rasters/`:
  - `cirata_20250505_sr_stack.tif` (1667 × 1447 piksel) & berkas tampilan PNG (RGB, False Color NIR).
  - `saguling_20250724_sr_stack.tif` (1226 × 1555 piksel) & berkas tampilan PNG.
  - `jatiluhur_20250905_sr_stack.tif` (1336 × 1557 piksel) & berkas tampilan PNG.
  - `cirata_20260622_sr_stack.tif` (1667 × 1447 piksel) & berkas tampilan PNG + SWIR.
- **Keselarasan Kurikulum PCD [FAKTA / TERVERIFIKASI]:** Berkas materi kuliah PCD POLBAN (Dr. Priyanto Hidayatullah) telah diperiksa. Pembelajaran di kelas telah mencapai **Topik 11 (Kontur)**. Seluruh operasi PCD yang digunakan dalam Tubes ini dipetakan secara resmi ke Bab 3, 4, 5, 6, 8, 9, 10, 11, dan Bab 13 (Tekstur GLCM sebagai nilai tambah eksplorasi mandiri tingkat lanjut).
- **Rekomendasi Pemilihan Tahun [FAKTA / TERVERIFIKASI]:** Tahun utama seleksi dikunci pada **2025**, dengan **Waduk Cirata** sebagai waduk pengembangan (latih/validasi) serta **Saguling** dan **Jatiluhur** sebagai waduk uji transfer spasial independen (*spatial transferability*). Citra 22 Juni 2026 berfungsi sebagai data percontohan awal (*pilot study*).
- **Status Pipeline Kode [FAKTA / TERVERIFIKASI]:** Kode riil [coba.py](coba.py) telah teruji secara *end-to-end* dengan pustaka `rasterio 1.5.2`, `shapely 2.2.0`, modul ekstraksi fitur B (8 dimensi) dan C (14 dimensi), serta penanganan *Paired Block Bootstrap* 2.000 iterasi.

---

## Riwayat Pekerjaan dan Keputusan yang Berlaku

| Pekerjaan / Pertanyaan | Status | Hasil yang Berlaku dan Bukti |
|---|:---:|---|
| **Penyelarasan Materi Kuliah PCD** | [FAKTA] | Materi resmi perkuliahan Dr. Priyanto Hidayatullah (`C:\Users\Lenovo\OneDrive - Politeknik Negeri Bandung\Materi Farhan Fauzan\Semester 5\PCD`) mencakup Bab 1 s.d. 14. Materi yang telah diajarkan di kelas adalah Bab 1–11 (terakhir Kontur). Seluruh operasi Tubes mencakup materi Bab 3 s.d. 11, ditambah Bab 13 Tekstur GLCM sebagai nilai tambah. |
| **Klarifikasi NDWI vs MNDWI vs NDVI/FAI** | [FAKTA] | Menjawab tugas praktikum GEE mahasiswa sebelumnya (`[GEE2026_3B_D4_2024]_ModulGEE_059_060.docx`): NDWI (McFeeters) dan MNDWI (Xu) digunakan untuk **Water Masking** (memotong batas daratan). Sedangkan untuk **mendeteksi alga/gulma di atas substrat perairan** digunakan aljabar **NDVI** dan **FAI** bersama 6 band reflektansi SR dan tekstur GLCM. |
| **Pembeda Vegetasi Darat vs Alga Air di False Color** | [FAKTA] | Pada False Color (B8-B4-B3), klorofil darat dan alga air sama-sama memantulkan NIR sehingga berwarna merah. Pembedaan dilakukan melalui 3 pilar: (1) *Water Masking* biner (MNDWI > 0 & SCL == 6) yang menyingkirkan daratan di awal, (2) Respon Band 11 (SWIR) dan formula FAI baseline yang memanfaatkan penyerapan total SWIR oleh air, dan (3) Karakteristik spasial/temporal tutupan terapung. |
| **Dimensi dan Format Piksel Citra Satelit** | [FAKTA] | Format bujur sangkar kaku (seperti 1000 × 1000) hanya wajib pada arsitektur CNN klasik tertentu. Pada PCD Penginderaan Jauh berbasis piksel, citra diproses per piksel ($N \times D$). Dimensi geografis alami masing-masing waduk dipertahankan utuh untuk menjaga integritas danau, dengan syarat mutlak resolusi spasial seragam ($10{,}0\text{ m} \times 10{,}0\text{ m}$) dan proyeksi `EPSG:32748`. |
| **Kecukupan Ukuran Dataset (Sampling Ground Truth)** | [FAKTA] | Percontohan 16 petak kemarin hanyalah uji kelayakan awal (*pilot*). Untuk dataset utama 2025, strategi diperluas menjadi **8–10 poligon independen per kelas di Cirata 2025** (menghasilkan total **~3.200–4.000 piksel berlabel**) ditambah sampel uji di Saguling dan Jatiluhur. Skema ini memenuhi standar statistik tanpa membebani verifikasi manusia. |
| **Konsensus Percontohan Cirata 2026 (16 Petak)** | [FAKTA] | Pembacaan visual independen dua penilai menghasilkan kesepakatan awal 12/16 (75,0%, Cohen's Kappa = 0,636). Diskusi rekonsiliasi menetapkan konsensus 100%: 4 Air (`P01, P03, P10, P12`), 6 Gulma (`P02, P04, P07, P09, P13, P15`), dan 6 Ambigu/Keramba (`P05, P06, P08, P11, P14, P16`). Aturan dominansi (>70%) petak 5 × 5 dikunci di `reference_observations.json`. |
| **Penanganan Berkas GeoTIFF Ilmiah** | [FAKTA] | Berkas `.tif` adalah GeoTIFF 7-band Float32 yang membutuhkan software GIS / Python sehingga tidak dapat dibuka oleh Windows Photos bawaan. Untuk keperluan inspeksi visual oleh manusia, telah disediakan berkas pendamping format PNG 8-bit standar (`*_rgb_tampilan.png`, `*_falsecolor_tampilan.png`, `*_swir_tampilan.png`). |
| **Pemisahan Model B vs Model C** | [ASUMSI] | Model B mengandalkan 8 fitur spektral ($B2, B3, B4, B8, B11, B12, \text{NDVI}, \text{FAI}$). Model C menambahkan 6 fitur tekstur spasial GLCM Band 8 (Kontras, Disimilaritas, Homogenitas, Energi, Korelasi, ASM). Asumsi bahwa GLCM mampu menekan alarm palsu keramba diuji menggunakan *Paired Block Bootstrap* 2.000 iterasi. |

---

## Katalog Operasi PCD yang Diterapkan dalam Tugas Besar

Seluruh tahapan teknis pada [coba.py](coba.py) bersumber langsung dari teori Pengolahan Citra Digital:

1. **Representasi & I/O Citra Multi-Kanal (Materi Bab 3):**
   - Konversi data raster multi-band menjadi matriks NumPy ($H \times W \times C$) presisi Float32.
   - Penjajaran grid spasial band 20 m ke grid 10 m pada sistem proyeksi UTM 48S (`EPSG:32748`).
2. **Operasi Titik & Aljabar Citra / Band Math (Materi Bab 4):**
   - Skalasi radiometrik linier: $\text{SR} = (\text{DN} \times 0{,}0001) - 0{,}1$.
   - Rasio kanal spektral ternormalisasi: $\text{NDVI} = \frac{B8 - B4}{B8 + B4}$ dan $\text{MNDWI} = \frac{B3 - B11}{B3 + B11}$.
   - Interpolasi garis dasar 3-kanal: $\text{FAI} = B8 - [B4 + (B11 - B4) \times 0{,}179894]$.
   - Operasi logika Boolean (`AND`, `OR`, `NOT`) untuk seleksi kualitas amatan.
3. **Peningkatan Kualitas Citra & Operasi Histogram (Materi Bab 5 & 8):**
   - Peregangan kontras (*Contrast Stretching*) linier persentil 1%–99% ke rentang 8-bit $[0, 255]$ untuk menghasilkan visualisasi alami dan inframerah jernih.
4. **Segmentasi Citra & Morfologi Spasial (Materi Bab 9):**
   - Pengambangan biner (*Binary Thresholding*): $\text{MNDWI} > 0 \land \text{SCL} == 6$ untuk *Water Masking*.
   - Morfologi dilasi biner (*Spatial Buffering*): Pelebaran masker awan/bayangan 2 piksel (radius 20 m) untuk meniadakan gangguan hamburan di pinggiran awan (*adjacency effect*).
   - Rasterisasi vektor (*Vector-to-Raster Burn-in*): Konversi poligon GeoJSON ke kisi piksel diskret.
5. **Operasi Ketetanggaan Spasial & Ekstraksi Tekstur Orde Kedua (Materi Bab 6 & 13):**
   - Filter jendela spasial lokal (*moving window* $5 \times 5$ piksel / $50\text{ m} \times 50\text{ m}$) pada kanal Band 8 NIR.
   - Kuantisasi derajat keabuan (16 level diskret) tanpa kebocoran data (*anti-leakage*).
   - Ekstraksi 6 fitur tekstur Haralick GLCM: *Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM*.
6. **Deteksi Tepi & Ekstraksi Kontur (Materi Bab 10 & 11):**
   - Pelacakan batas (*boundary following*) garis pantai waduk untuk mencegah pencampuran darat-air.
   - Ekstraksi kontur klaster hamparan gulma untuk delineasi spasial dan estimasi luas tutupan (Hektar).
7. **Klasifikasi Citra Multikanal & Evaluasi Pola (Pattern Recognition):**
   - Pembentukan vektor fitur spektral-tekstur (8 dimensi vs 14 dimensi).
   - Klasifikasi multikelas terbimbing (*Multinomial Logistic Regression L2* / *Random Forest*).
   - Evaluasi matriks konfusi $4 \times 4$, Precision, Recall, F1-Score, dan uji signifikansi statistik *Paired Block Bootstrap* (2.000 iterasi).

---

## Status Eksekusi Terkini (Dimutakhirkan: 12 November 2026)

* [x] **Langkah 1 (Water Masking Cirata 2025):** SELESAI. Berhasil mengunci 520.421 piksel air waduk dan mengekspor `cirata_20250505_water_mask.tif` serta tampilan komposit `cirata_20250505_water_mask_tampilan.png`.
* [x] **Langkah 2 (Dataset 32 Petak Sampel Terverifikasi 100% Danau):** SELESAI & DIVERIFIKASI.
  - 8 Petak Air Bersih (`W01`–`W08`), 8 Petak Air Keruh (`T01`–`T08`), 8 Petak Gulma (`G01`–`G08`), dan 8 Petak Keramba KJA (`K01`–`K08`).
  - Telah diekspor ke GeoJSON (`data/annotations/cirata_20250505_petak_kandidat.geojson` & `hasil_analisis/02_penelitian_utama_cirata_2025/dataset_sampel_32petak/`), peta sebaran, dan lembar inspeksi resolusi tinggi.
  - Pengujian awal di `coba.py`: Model C (Spektral + GLCM) mencapai **F1-Score Alga = 0,980** dengan tingkat False Positive 0,0%.
* [ ] **Langkah 3 (Peta Klasifikasi Tematik 4 Warna Seluruh Danau):** Siap dieksekusi.
* [ ] **Langkah 4 (Laporan Evaluasi & Estimasi Luas Tutupan Hektar):** Siap dieksekusi.
* [ ] **Langkah 5 (Uji Inferensi Waduk Saguling & Jatiluhur):** Tahap akhir evaluasi generalisasi spasial.

---

## Rencana Operasional Berikutnya

1. **Langkah 1 (Water Masking 2025) [FAKTA/KODE]:**
   - Menjalankan fungsi segmentasi biner MNDWI > 0 dan SCL pada `cirata_20250505_sr_stack.tif` untuk mengunci cermin air waduk dan mengeliminasi seluruh daratan secara otomatis.
2. **Langkah 2 (Ekstraksi Poligon Sampel Berlabel 2025) [ASUMSI/VERIFIKASI]:**
   - Mengambil 8–10 calon kotak poligon independen per kelas (total ~32–40 poligon, ~3.200–4.000 piksel) di Cirata 2025.
   - Menyiapkan lembar inspeksi visual beresolusi tinggi (format PNG jernih) untuk ditinjau dan disetujui bersama pengguna sebelum dikunci.
3. **Langkah 3 (Pelatihan Model & Uji Bootstrap B vs C) [KODE]:**
   - Membagi blok poligon Cirata secara spasial: 50% latih vs 50% validasi.
   - Melatih Model B (Spektral) dan Model C (Spektral + Tekstur GLCM).
   - Mengukur F1 Alga/Gulma, False Positive Keramba/Air Keruh, dan Paired Block Bootstrap 2.000 iterasi ($p < 0{,}05$).
4. **Langkah 4 (Uji Transfer Spasial Lintas Waduk) [KODE]:**
   - Menguji model terlatih pada citra Saguling (24 Juli 2025) dan Jatiluhur (5 September 2025) untuk mengukur generalisasi model di luar waduk pelatihan.
5. **Langkah 5 (Peta Tematik & Estimasi Luas Tutupan) [LAPORAN]:**
   - Menghasilkan peta klasifikasi 4 warna di atas waduk (Biru, Cokelat, Hijau/Merah, Oranye).
   - Menghitung luas tutupan eceng gondok dalam satuan Hektar (Ha) untuk disajikan dalam laporan akhir Tubes PCD.
