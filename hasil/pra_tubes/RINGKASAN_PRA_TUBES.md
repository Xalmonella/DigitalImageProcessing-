# Ringkasan Pengolahan Pra-Tubes

Diperbarui 13 November 2026. Pekerjaan sekarang menghasilkan empat citra yang cakupannya diperbaiki, tampilan, mask kualitas, NDVI/FAI, kandidat batas waduk dan pemeriksaan label. Tidak ada pelatihan ML atau klaim akurasi empat kelas.

## Penjelasan sederhana

Bayangkan citra sebagai foto besar yang dipotong dari satelit. Pemeriksaan menemukan bahwa potongan lama memotong bagian waduk. Potongannya diperluas pada tanggal dan produk yang sama. Selanjutnya peta batas ditempelkan di atas foto, lalu dicek apakah batas dan contoh label cocok. Ketika batas peta berbeda dengan air yang terlihat, perbedaan itu dicatat dan belum dipaksa menjadi keputusan akhir.

## Dataset dan perbaikan yang selesai

Empat TIFF berisi enam kanal pantulan cahaya dan satu kanal kualitas SCL. Grid analisis 10 m EPSG:32748; SWIR/SCL asal 20 m. Tanggal dan ID produk tetap. COG yang digunakan sudah dikurangi 1000 DN dari JP2, sehingga reflektansi dihitung dengan COG_DN x 0,0001. Kesalahan offset ganda pada versi awal telah diperbaiki, dan dataset sekarang dibangun ulang dari COG untuk cakupan baru.

Kotak lama hanya mencakup sekitar 99,34% poligon utama OSM Cirata, 84,02% Saguling, 60,22% Jatiluhur. Kini seluruh poligon peta kandidat masuk ke ROI. Ini belum membuktikan seluruh genangan aktual sama dengan poligon tersebut. [Audit perluasan](../pemeriksaan_data/perluasan_cakupan.json) menyimpan ukuran/batas lama dan baru. Pada overlap, SCL identik dan galat band asli 10 m kurang dari 0,0000002. SWIR diresampling ulang pada grid baru.

Audit sumber diulang pada 9 posisi x 6 band x 4 pengamatan, total 216 nilai COG, ditambah 8 pasangan merah/NIR COG–JP2. Semuanya lulus; bukti URL dan koordinat ada di [verifikasi reflektansi](../pemeriksaan_data/verifikasi_reflektansi_sumber.json). Riwayat offset dijelaskan [pengembang sumber](https://github.com/Element84/earth-search/discussions/26) dan ketidakkonsistenannya dicatat pada [repositori penyedia](https://github.com/Element84/earth-search/issues/71).

## Batas waduk dan alasan pemilihannya

Sumber awal adalah [Cirata](https://www.openstreetmap.org/relation/551779), [Saguling](https://www.openstreetmap.org/relation/296847), [Jatiluhur](https://www.openstreetmap.org/relation/6495627). Batas ini terpisah dari threshold spektral citra sehingga tidak otomatis membuang gulma yang tidak diberi kelas air oleh SCL.

Audit sampel menemukan perairan barat Cirata di luar poligon utama. Sumber OSM menempatkannya dalam [objek perairan lain](https://www.openstreetmap.org/relation/20311038), yang berbagi batas sekitar 76,73 m dengan Cirata. Objek tersebut disertakan sebagai konteks inlet, dengan asal dan alasan tercatat. Penemuan sumber tambahan dipicu audit label dan merupakan penyesuaian eksploratif yang didokumentasikan. Tidak ada poligon yang digambar mengikuti lokasi sampel untuk membuat cakupannya tampak baik.

Snapshot OSM dan geometri berada di ../../dataset/batas_waduk. Versi/waktu edit sumber dicatat. Waktu edit tersebut bukan tanggal pengukuran garis air dan tidak memastikan kondisi pada 2025 atau 2026. [API sumber](https://wiki.openstreetmap.org/wiki/API_v0.6) dipakai untuk membaca anggota poligon; [polygonize_full](https://shapely.readthedocs.io/en/stable/reference/shapely.polygonize_full.html) memeriksa potongan garis, ujung terputus dan ring tidak valid. Pulau/lubang daratan dipertahankan.

Setiap TIFF mask_waduk sekarang berisi tiga band 0/1: dalam poligon kandidat, interior minimal 20 m dari batas, dan zona tepian ±20 m. Nilai nodata cadangan 255. Zona 20 m adalah pilihan operasional untuk menandai tepi yang perlu diperiksa, bukan ketelitian OSM yang sudah diukur. Sumber © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright).

| Waduk | Tanggal | Baris x kolom TIFF | Piksel dalam kandidat domain | Lolos kualitas ketat di domain |
|---|---|---:|---:|---:|
| Cirata | 2025-05-05 | 1683 x 1578 | 564,883 | 99.46% |
| Cirata | 2026-06-22 | 1683 x 1578 | 564,883 | 97.78% |
| Jatiluhur | 2025-09-05 | 2185 x 2036 | 713,061 | 99.80% |
| Saguling | 2025-07-24 | 1449 x 2252 | 357,080 | 100.00% |

Jumlah piksel domain merupakan luas rasterisasi peta, bukan luas genangan sebenarnya. Angka persentase adalah cakupan kualitas yang lolos SCL di dalam batas kandidat, bukan akurasi deteksi.

## Apa yang ditemukan pada label

Pada 32 petak Cirata 2025 terdapat 800 piksel usulan. Kandidat batas mencakup 621 dan mengeluarkan 179 piksel. Untuk sampel keruh, hanya 58/200 yang masuk. G02 masuk 13/25 dan G04 0/25. Citra menunjukkan perairan di beberapa area di luar peta. Temuan ini belum menentukan bahwa peta atau label pasti salah; batas bertanggal dan sumber label perlu ditinjau.

Keputusan pengguna adalah memisahkan petak campuran per piksel jika identitasnya dapat didukung, lalu menggunakan 99 pada bagian yang belum pasti. Pembesaran tampilan tidak menambah detail sumber. Sebagian bentuk dapat terlihat seperti air atau vegetasi, sementara subkelas jernih/keruh atau vegetasi darat/terapung tetap belum pasti.

G02/G04/K01 diperiksa pada grid baru. Sebanyak 75 piksel masih ambigu untuk empat kelas berdasarkan bukti yang tersedia. Review ini tercatat di GeoJSON yang sama. Identitas usulan, geometri dan konfirmasi pengguna tetap tersimpan. Saat label dirasterisasi, kode review piksel mengesampingkan usulan petak pada bagian tersebut. Hasil sebelum mask/domain adalah 200 jernih, 200 keruh, 150 gulma, 175 keramba dan 75 ambigu. Sisa 725 adalah label usulan yang belum otomatis menjadi ground truth final. Tidak ada label empat kelas baru yang diklaim terkonfirmasi.

Petak 2026 tetap 16/400 piksel dengan rujukan independen belum lengkap; 396 piksel masuk batas kandidat dan 4 di luar. Lembar 16 petak dibuat ulang berdasarkan geometri geografis, karena nomor baris/kolom lama tidak mengikuti grid yang diperluas.

## Mask kualitas, indeks dan tampilan

RGB memakai B4/B3/B2, false color B8/B4/B3, SWIR B12/B11/B4. Peregangan 1,5–98,5 persentil hanya untuk tampilan dan dihitung per citra. Terang/gelap antargambar belum merupakan ukuran perubahan kualitas air.

Mask ketat mengecualikan SCL 0/1/3/8/9/10/11 dan buffer radius 20 m dari 3/8/9/10. Diagnostik mengecualikan 0/1/8/9/11 dan mempertahankan bayangan/cirrus sebagai flag. Keduanya mengecualikan band hilang dan kode SCL tidak dikenal. Ini belum menjamin semua awan tipis, haze atau glint hilang. Glint belum diberi flag/dikoreksi. Awan tebal tetap tidak teramati.

Empat TIFF indeks memuat NDVI ketat, FAI ketat, NDVI diagnostik, FAI diagnostik. Nodata -9999; penjaga penyebut NDVI 0,000001; k FAI 170/945. Indeks tetap disimpan untuk seluruh ROI termasuk daratan, agar perairan yang berada di luar kandidat peta tidak hilang dari pemeriksaan. Kandidat domain belum dipakai sebagai mask final. Warna PNG NDVI [-1,1] dan FAI [-0,05,0,15]; angka TIFF tidak dipotong mengikuti rentang warna.

Persentase pada lembar umum memakai seluruh kotak ROI, berbeda dari tabel domain di atas.

| Waduk | Tanggal | Ketat / seluruh ROI | Diagnostik / seluruh ROI |
|---|---|---:|---:|
| Cirata | 2025-05-05 | 98.73% | 99.59% |
| Cirata | 2026-06-22 | 96.63% | 98.87% |
| Jatiluhur | 2025-09-05 | 89.73% | 93.06% |
| Saguling | 2025-07-24 | 100.00% | 100.00% |

## Berkas untuk dibuka

- [Perbandingan batas empat citra](../mask_waduk/perbandingan_domain_waduk.png) dan [perbandingan RGB](perbandingan_empat_pengamatan.png).
- [Lembar 32 petak](../inspeksi_sampel/cirata_20250505_review_32petak.png), [petak prioritas](../inspeksi_sampel/cirata_20250505_prioritas_campuran.png), [konflik batas perairan barat](../inspeksi_sampel/cirata_20250505_konflik_batas.png).
- [Audit domain](../pemeriksaan_data/pemeriksaan_domain_waduk.json), [review label](../pemeriksaan_data/peninjauan_label_campuran.json), [verifikasi domain/label](../pemeriksaan_data/verifikasi_domain_label.json).
- [Ringkasan pengolahan](ringkasan_pengolahan.json) dan [pemeriksaan hasil ilmiah](../pemeriksaan_data/pemeriksaan_hasil_pra_tubes.json).

## Langkah berikutnya dan cara menjalankan

Prioritas berikutnya adalah batas genangan bertanggal dan sumber/peninjau kedua untuk label campuran serta keruh. Setelah domain dan label layak, threshold demonstrasi dipilih dari Cirata 2025 lalu diterapkan tetap pada pengamatan lain. Segmentasi empat kelas, pembersihan objek segmentasi dan akurasi belum dihasilkan. Melanjutkan segmentasi dengan mengeluarkan hampir seluruh sampel keruh akan membuat pengujian pertanyaan utama tidak memadai.

Dari folder utama, jalankan python pipeline_pcd.py, python -m scripts.periksa_hasil_pra_tubes, dan python -m scripts.periksa_domain_label. Lingkungan memerlukan NumPy, rasterio, Pillow dan Shapely; rincian ada di README. Pengulangan lokal tidak mengunduh ulang citra. Unduhan ulang cakupan dapat dijalankan dengan python -m scripts.domain_waduk --perluas-citra; sumber/indeks harus diperiksa dan dibangun ulang jika grid berubah. Skrip tinjau_label_campuran membuat lembar pemeriksaan dan mempertahankan review piksel yang lebih baru pada koordinat fisik yang sama.
