# Panduan Folder Tugas Besar PCD

Mulai dari [PROGRES_PROYEK.md](PROGRES_PROYEK.md) untuk status terbaru. Penjelasan hasil pengolahan dan cara membacanya berada di [ringkasan pra-tubes](hasil/pra_tubes/RINGKASAN_PRA_TUBES.md).

## Tahap tubes: ML dan bahan verifikasi

Pengguna mengizinkan ML pada 19 November 2026. Jalankan setelah keluaran pra-tubes tersedia:

```powershell
python -m scripts.eksperimen_ml_tubes
python -m scripts.siapkan_review_tubes
python -m scripts.verifikasi_area_pengguna
python -m scripts.analisis_kesalahan
python -m scripts.periksa_ml_tubes
```

Gunakan Python 3.12 dan dependensi pada [requirements.txt](requirements.txt). Model utama multinomial L2/solver Newton memakai NumPy; pembanding Random Forest memakai scikit-learn/SciPy. Dependensi lokal ada di tmp/pemeriksaan_citra/python_deps. Model dilatih pada label sementara; semua prediksi eksploratif. Perintah review tidak mengesahkan usulan atau mengganti label/domain aktif. Skrip verifikasi menggunakan anotasi pengguna yang disimpan di arsip/eksplorasi_citra; tidak mengandalkan Temp jika sumber arsip sudah tersedia.

[Laporan tubes](hasil/ml_tubes/LAPORAN_TUBES.md) menjelaskan LR/RF, validasi tersarang, threshold pengembangan serta kehilangan cakupan review. Satu model JSON menyimpan LR dan RF tanpa pickle. TIFF prediksi yang sama kini 10 band: 1-2 baseline LR B/C, 3 OSM, 4 zona objek lain, 5-6 kandidat model terpilih B/C, 7-8 keluaran review B/C, 9-10 bit alasan review. Bit 1=skor rendah, 2=selisih rendah, 4=di luar envelope latih, 8=B/C berbeda, 16=zona objek lain, 32=tidak valid. TIFF PCD yang sama kini 7 band; band lama 1-4 dipertahankan, 5=aturan latih, 6=kandidat gulma C mentah, 7=alarm didukung dengan 255 sebagai review/tidak teramati. Keramba ungu tanpa bounding box. PNG ringkas memakai domain kandidat; angka ilmiah serta flag lengkap ada di TIFF/JSON. Semua hasil diperbarui di lokasi yang sama, bukan salinan versi baru.

Aturan akhir pengembangan NDVI>0,4 DAN FAI>0,003 berasal dari Cirata 2025 sementara. Model utama tetap LR karena RF belum lebih baik. Skor tinggi belum menjadi akurasi final; 200 piksel keruh hanya dua kelompok spasial. Mode review C menyisakan 64,4% cakupan sampel dan recall gulma 0,88 terhadap seluruh rujukan sementara. Bandingkan prediksi mentah, piksel diterima dan piksel review; jangan menilai keberhasilan hanya dari bagian diterima.

## Anotasi visual manual

[Lembar anotasi manual](hasil/review_tubes/ANOTASI_MANUAL.md) memuat 10 area contoh Cirata 5 Mei 2025, gambar sumber, alasan, GeoJSON dan mask. Label visual diterima melalui konfirmasi pengguna: M01/M02 jernih optik, M05/M06 alga/gulma, M07/M08/M09 keramba (7 area, 2.053 piksel). Catatan campuran struktur/air/vegetasi M09 tetap disimpan; kelasnya 3. M10 dikonfirmasi sebagai PLTS dan dikeluarkan dari empat kelas (99). M03/M04 belum dapat dipastikan keruh atau dipengaruhi dasar dangkal, sehingga diubah ke 99 dan tidak disetujui untuk pelatihan. Perbandingan dua tanggal dengan rentang warna tetap serta pemeriksaan batimetri tersedia di laporan yang sama. Gunakan flag penerimaan GeoJSON untuk menyusun dataset. Model/dataset aktif tetap.

Jalankan `python -m scripts.anotasi_visual_manual` untuk menggambar ulang keputusan digitasi pada nama berkas yang sama. Skrip menyaring piksel sumber/kualitas yang tidak layak, memeriksa kesesuaian raster-vektor dan hash masukan, serta mempertahankan riwayat review pengguna. Nilai mask 0/1/2/3 adalah kelas operasional, 99 belum pasti/objek lain, dan 255 belum dilabeli/nodata. Penerimaan label visual dicatat eksplisit; dataset aktif belum digabung atau dilatih ulang. Input tetap GeoTIFF multispektral; rencana screenshot dibatalkan.

## Analisis kasus per piksel

[Analisis kesalahan](hasil/analisis_kesalahan/ANALISIS_KESALAHAN.md) memisahkan ketidakcocokan aturan indeks, kelas ML, dan keputusan review. Folder hasil/analisis_kesalahan berisi dua lembar PNG (25 piksel usulan keramba dan lima piksel usulan gulma), CSV koordinat/indeks/skor OOF, GeoJSON footprint piksel, ringkasan audit dengan hash dan snapshot katalog rujukan. Semua hasil ditimpa pada nama yang sama saat diulang.

Pada 25 kasus keramba yang lolos indeks, C OOF tetap memprediksi keramba pada seluruh piksel. Empat dari lima kasus gulma terlewat indeks dikenali C sebagai gulma; kelimanya ditahan untuk review. Dua kasus G03 gagal FAI>0,02 di fold 1 tetapi lolos FAI>0,003 pada aturan fit ulang. Karena itu tabel validasi dan peta model fit ulang dapat berbeda. Geometri kasus/kisi 5x5 bukan bounding box objek, dan koordinat tidak membuat label otomatis sah.

Jalankan `python -m scripts.analisis_kesalahan --perbarui-rujukan` untuk membaca ulang metadata STAC publik pada bbox kasus. Tanpa opsi itu snapshot yang sama dipakai secara offline. Tidak ada label atau model yang ditulis ulang oleh audit. Ekspor kasus merupakan hasil diagnosis; bukan dataset uji acak/independen atau sumber label latih baru. Gambar sumber tetap 10/20m dan tidak ditingkatkan secara generatif.

Cakupan pra-tubes adalah penyiapan empat citra nyata, pemeriksaan label, mask kualitas, indeks, segmentasi awal dan morfologi. Perbaikan kalibrasi/cakupan, tampilan, mask kualitas, NDVI/FAI, kandidat domain serta review label sudah tersedia. Tahap tubes menambahkan segmentasi ML eksploratif empat kelas dan demonstrasi morfologi sinyal biner. Domain bertanggal serta label/evaluasi final masih memerlukan verifikasi.

## Dataset masukan

[dataset/citra_satelit](dataset/citra_satelit) berisi tepat **empat TIFF pengamatan**, masing-masing enam band optik B2, B3, B4, B8, B11, B12 dan satu SCL, beserta metadata JSON. Grid 10 m EPSG:32748; SWIR dan SCL berasal dari resolusi 20 m. Crop diperluas untuk memuat seluruh poligon peta kandidat; ukuran baris x kolom kini Cirata 1683 x 1578, Saguling 1449 x 2252, Jatiluhur 2185 x 2036. Tanggal/ID produk tetap.

| Awal nama berkas | Waduk dan tanggal | Peran |
|---|---|---|
| cirata_20250505 | Cirata, 5 Mei 2025 | Pengembangan |
| saguling_20250724 | Saguling, 24 Juli 2025 | Calon uji transfer |
| jatiluhur_20250905 | Jatiluhur, 5 September 2025 | Calon uji transfer |
| cirata_20260622 | Cirata, 22 Juni 2026 | Percontohan |

Akhiran _multiband.tif menandai masukan. Jumlah berkas TIFF hasil pengolahan tidak menambah jumlah pengamatan satelit.

[dataset/label_sampel](dataset/label_sampel) berisi label sementara 32 petak Cirata 2025 dan percontohan 16 petak Cirata 2026. Konfirmasi pengguna dan audit AI dicatat pada GeoJSON. Sumber serta catatan peninjauan berada di catatan_sumber_dan_review.json. Geometri, identitas usulan kelas dan catatan konfirmasi pengguna dipertahankan. Review G02/G04/K01 memberi 99 pada 75 piksel yang belum pasti; pembaca label menerapkannya sebagai pengecualian operasional. Atribut mean_ndvi/mean_fai dihitung ulang dari indeks ketat; FAI sekarang dalam satuan reflektansi, disertai jumlah piksel valid.

## Hasil pengolahan

| Folder | Isi |
|---|---|
| [hasil/tampilan_citra](hasil/tampilan_citra) | Dua belas PNG RGB, false color NIR dan SWIR |
| [hasil/mask_kualitas](hasil/mask_kualitas) | Empat TIFF mask kualitas enam band, nilai 0/1 |
| [hasil/indeks_spektral](hasil/indeks_spektral) | Empat TIFF berisi NDVI ketat, FAI ketat, NDVI diagnostik, FAI diagnostik |
| [hasil/pra_tubes](hasil/pra_tubes) | Empat lembar ringkasan citra, perbandingan empat pengamatan, JSON hitungan dan penjelasan |
| [hasil/pemeriksaan_data](hasil/pemeriksaan_data) | Bukti sumber COG/JP2 dan pemeriksaan integritas hasil |
| [hasil/mask_waduk](hasil/mask_waduk) | Empat TIFF domain OSM kandidat 3-band 0/1, zona tepian serta PNG; belum menjadi batas genangan final |
| [hasil/inspeksi_sampel](hasil/inspeksi_sampel) | Lembar peninjauan dan peta lokasi sampel |

PNG hanya untuk melihat pola. Nilai ilmiah, koordinat dan status mask berada di TIFF/JSON. Persentase lolos mask menggunakan seluruh ROI termasuk daratan, sehingga belum menjadi ukuran luas waduk atau akurasi.

## Menjalankan pra-tubes

Jalankan dari folder utama Tubes dengan Python yang memiliki NumPy, rasterio, Pillow dan Shapely.

```powershell
python pipeline_pcd.py
python -m scripts.periksa_hasil_pra_tubes
python -m scripts.periksa_domain_label
```

Perintah pertama mengolah keempat citra tanpa ML. Perintah kedua memeriksa sumber yang telah dicatat, grid, SCL/nodata, mask dan rumus indeks. Perintah ketiga memeriksa cakupan/batas, overlap, identitas label dan penerapan review piksel. Snapshot OSM serta GeoJSON di dataset/batas_waduk diperlukan untuk reproduksi. Bukti sumber tersimpan diperlukan sebelum pengolahan pertama. Pemeriksaan sumber daring dapat diperbarui dengan `python -m scripts.periksa_kalibrasi_sumber --online`.

Lingkungan Python 3.13 lokal pada laptop ini sudah memiliki paket inti (`numpy`, `rasterio`, `Pillow`, `shapely`, `scipy`, `scikit-learn`) sehingga semua perintah di atas dapat langsung dijalankan tanpa menyetel `PYTHONPATH`.

> **Catatan kompatibilitas:** Jika memakai Python 3.12 dari cache runtime (`C:/Users/Lenovo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe`), barulah sertakan `PYTHONPATH` ke `tmp/pemeriksaan_citra/python_deps` (karena *binary* `rasterio` di folder tersebut dikompilasi khusus untuk Python 3.12 dan akan memicu `ModuleNotFoundError: No module named 'rasterio._base'` jika dipaksa dimuat di Python 3.13).

```powershell
# Jika memakai Python 3.13 lokal (disarankan):
python pipeline_pcd.py
python -m scripts.periksa_hasil_pra_tubes
python -m scripts.periksa_domain_label

# Khusus jika memakai Python 3.12 dari cache runtime:
$env:PYTHONPATH=(Resolve-Path 'tmp/pemeriksaan_citra/python_deps').Path
$env:PYTHONDONTWRITEBYTECODE='1'
& 'C:/Users/Lenovo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' pipeline_pcd.py
& 'C:/Users/Lenovo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -m scripts.periksa_hasil_pra_tubes
& 'C:/Users/Lenovo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -m scripts.periksa_domain_label
```

Koreksi offset memiliki penanda pada TIFF untuk mencegah penambahan 0,1 berulang. Pengulangan memperbarui hasil pada lokasi yang sama. Skrip utama mempertahankan geometri, identitas usulan kelas dan catatan review label, serta memperbarui statistik indeks. Pembaca label menghormati review per piksel pada GeoJSON. ML tidak dijalankan.

## Fungsi skrip

| File | Fungsi dan tempat menjalankan |
|---|---|
| [pipeline_pcd.py](pipeline_pcd.py) | Pintu masuk pra-tubes serta fungsi eksperimen ML untuk tahap berikutnya; Python laptop |
| [scripts/olah_pra_tubes.py](scripts/olah_pra_tubes.py) | Koreksi terverifikasi, mask dua mode, indeks dan lembar hasil; Python laptop |
| [scripts/periksa_kalibrasi_sumber.py](scripts/periksa_kalibrasi_sumber.py) | Audit COG/JP2 publik dan validasi sampel lokal; Python laptop |
| [scripts/periksa_hasil_pra_tubes.py](scripts/periksa_hasil_pra_tubes.py) | Pemeriksaan keluaran ilmiah pada seluruh piksel; Python laptop |
| [scripts/domain_waduk.py](scripts/domain_waduk.py) | Susun poligon OSM, domain kandidat, audit cakupan dan perluasan crop bila diperlukan |
| [scripts/tinjau_label_campuran.py](scripts/tinjau_label_campuran.py) | Buat lembar review 32/16 petak dan catat ketidakpastian per piksel; pertahankan review yang lebih baru |
| [scripts/periksa_domain_label.py](scripts/periksa_domain_label.py) | Periksa batas, zona tepian dan penerapan review 99 tanpa ML |
| [scripts/buat_tampilan_citra.py](scripts/buat_tampilan_citra.py) | Pembuatan ulang RGB/NIR/SWIR dari stack terkalibrasi |
| [scripts/unduh_cirata_2025.py](scripts/unduh_cirata_2025.py) | Pembentuk stack dari COG yang ID produknya sudah diaudit |
| [scripts/unduh_saguling_jatiluhur.py](scripts/unduh_saguling_jatiluhur.py) | Pengunduhan dua waduk melalui pembentuk yang sama |
| [scripts/unduh_cirata_2026.py](scripts/unduh_cirata_2026.py) | Pengunduhan percontohan melalui pembentuk yang sama |
| [pipeline_pcd_waduk.ipynb](pipeline_pcd_waduk.ipynb) | Notebook pra-tubes; Jupyter/VS Code dari folder Tubes |
| [gee_waduk_sentinel2.js](gee_waduk_sentinel2.js) | Alternatif pengambilan data; GEE Code Editor |
| [scripts/buat_kandidat_sampel_cirata.py](scripts/buat_kandidat_sampel_cirata.py) | Skrip eksploratif pemilihan calon petak. Menolak mengganti GeoJSON aktif yang sudah memiliki catatan peninjauan. |

Skrip pengunduhan dapat menimpa TIFF/metadata. Produk baru harus diaudit terlebih dahulu. Jika grid berubah, perbarui audit sumber dengan --online lalu bangun ulang seluruh hasil. Batas OSM tidak otomatis dipakai memotong indeks karena masih ada konflik dengan genangan/label. Fungsi simulasi dan ML di pipeline_pcd.py disimpan untuk tahap tubes, tanpa dipanggil oleh perintah utama pra-tubes.

## Dokumen, arsip dan aturan penyimpanan

KONTEKS_PROYEK.md menyimpan tujuan, aturan dan sumber. PROGRES_PROYEK.md menyimpan keadaan serta pekerjaan berikutnya. PROTOKOL_TAHAP_1.md dan SPESIFIKASI_TAHAP_2.md menyimpan rancangan penelitian. reference berisi paper. dataset/batas_waduk berisi sumber/geometri OSM, © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright). GEE adalah jalur alternatif yang cakupan ROI-nya diperbarui; belum dijalankan ulang pada sesi ini. arsip/eksplorasi_citra berisi katalog/crop dan rujukan eksplorasi, sedangkan arsip/skrip_versi_awal berisi skrip lama. tmp/pemeriksaan_citra/python_deps menyimpan pustaka pendukung.

Gunakan pola waduk_YYYYMMDD_jenis_file dan satu file acuan per keluaran. Timpa versi yang diperbaiki pada tempatnya. Perbarui progres/konteks dan ganti informasi yang usang. Saat bertukar folder dengan teman, sertakan berkas kode/data yang berubah bersama dokumen progres.
