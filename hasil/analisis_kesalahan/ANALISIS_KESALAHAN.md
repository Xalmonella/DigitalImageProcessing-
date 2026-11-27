# Analisis kesalahan tahap indeks dan ML

Cirata, 5 Mei 2025. Status: audit pengembangan pada label sementara; bukan validasi independen. Semua skor model pada kasus utama berasal dari bagian validasi luar (OOF), bukan model yang dilatih pada piksel kasus.

## Temuan utama

**FAKTA:** 25 piksel usulan keramba yang lolos aturan indeks tersebar pada 5 petak dan 5 grup spasial. C menghasilkan kelas keramba pada 25/25 piksel tersebut. Angka 25 bukan jumlah keramba individual atau 25 kesalahan model C.

**FAKTA:** 5 piksel usulan gulma yang tidak lolos aturan indeks berada pada 2 petak dan 2 grup. C menghasilkan gulma pada 4/5 piksel. Seluruh 5 piksel ditahan sebagai review oleh prosedur OOF.

**ASUMSI:** ketidakcocokan indeks dapat berkaitan dengan vegetasi pada/di sekitar struktur, piksel campuran, respons spektral struktur, atau label petak yang belum tepat. Analisis ini tidak menetapkan salah satu penyebab sebagai fakta.

**PERLU VERIFIKASI:** rujukan independen dengan detail lebih tinggi, tanggal akuisisi yang sesuai, posisi yang selaras, dan keputusan kelas per piksel. Model yang sesuai label usulan belum mengonfirmasi label itu benar.

## Ringkasan per petak

| Petak | Jenis kasus indeks | Piksel | Fold | Grup | Prediksi C sesuai usulan | Review C |
|---|---|---:|---:|---:|---:|---:|
| G03 | index_FN_weed | 2 | 1 | 19 | 2/2 | 2 |
| G07 | index_FN_weed | 3 | 2 | 22 | 2/3 | 3 |
| K02 | index_FP_cage | 3 | 2 | 26 | 3/3 | 0 |
| K04 | index_FP_cage | 6 | 1 | 19 | 6/6 | 1 |
| K05 | index_FP_cage | 5 | 0 | 29 | 5/5 | 0 |
| K06 | index_FP_cage | 2 | 1 | 30 | 2/2 | 1 |
| K07 | index_FP_cage | 9 | 2 | 31 | 9/9 | 0 |

Gabungan kasus mencakup 7 petak dan 6 grup. Satu grup dapat memuat petak dari kelas berbeda. Piksel satu petak bukan pengamatan independen.

## Cara membaca dan membuka hasil

- [Lembar keramba](keramba_positif_indeks.png) dan [lembar gulma](gulma_terlewat_indeks.png): konteks RGB/NIR/SWIR, kisi posisi kasus, kelas C OOF, serta NDVI. Penyesuaian kontras hanya tampilan; tidak menambah detail 10/20 m.
- [CSV 30 piksel](kasus_indeks.csv): koordinat WGS84/UTM, ID petak, baris/kolom, nilai indeks, threshold fold, prediksi dan skor B/C OOF, flag kualitas/domain, serta kolom review kosong.
- [GeoJSON 30 footprint piksel](kasus_indeks.geojson): bisa dibuka di QGIS/GEE untuk mencocokkan lokasi dengan rujukan. Geometri adalah footprint nominal piksel, bukan delineasi objek keramba.
- [Ringkasan mesin dan seluruh fakta/asumsi per kasus](ringkasan_analisis.json). Tautan lokasi di CSV hanya penunjuk posisi; tanggal citra pada peta daring tidak otomatis 5 Mei 2025.

## Daftar kasus dan tes indeks yang menentukan

| ID kasus | Label usulan | Lon | Lat | NDVI | FAI | NDVI> / FAI> fold | Tes tidak lolos | C OOF / review |
|---|---:|---:|---:|---:|---:|---|---|---|
| G03_r1c1 | 2 | 107.2953998 | -6.7370291 | 0.47529 | 0.019099 | 0.4 / 0.02 | FAI | 2 / 99 |
| G03_r2c1 | 2 | 107.2954002 | -6.7371195 | 0.48730 | 0.014660 | 0.4 / 0.02 | FAI | 2 / 99 |
| G07_r4c5 | 2 | 107.2820273 | -6.7583335 | 0.33573 | 0.033396 | 0.4 / 0.003 | NDVI | 2 / 99 |
| G07_r5c1 | 2 | 107.2816661 | -6.7584256 | 0.37394 | 0.019276 | 0.4 / 0.003 | NDVI | 2 / 99 |
| G07_r5c5 | 2 | 107.2820278 | -6.7584239 | 0.23478 | 0.015698 | 0.4 / 0.003 | NDVI | 3 / 99 |
| K02_r1c1 | 3 | 107.3093653 | -6.7266589 | 0.40796 | 0.029994 | 0.4 / 0.003 | - | 3 / 3 |
| K02_r2c3 | 3 | 107.3095466 | -6.7267485 | 0.41880 | 0.016218 | 0.4 / 0.003 | - | 3 / 3 |
| K02_r3c3 | 3 | 107.3095470 | -6.7268389 | 0.41915 | 0.024559 | 0.4 / 0.003 | - | 3 / 3 |
| K04_r1c3 | 3 | 107.2888177 | -6.7409468 | 0.50728 | 0.038868 | 0.4 / 0.02 | - | 3 / 3 |
| K04_r1c4 | 3 | 107.2889081 | -6.7409464 | 0.54754 | 0.065073 | 0.4 / 0.02 | - | 3 / 99 |
| K04_r2c3 | 3 | 107.2888181 | -6.7410372 | 0.44395 | 0.026750 | 0.4 / 0.02 | - | 3 / 3 |
| K04_r2c4 | 3 | 107.2889085 | -6.7410367 | 0.44784 | 0.040521 | 0.4 / 0.02 | - | 3 / 3 |
| K04_r3c3 | 3 | 107.2888185 | -6.7411276 | 0.40197 | 0.026539 | 0.4 / 0.02 | - | 3 / 3 |
| K04_r5c5 | 3 | 107.2890002 | -6.7413075 | 0.48289 | 0.021982 | 0.4 / 0.02 | - | 3 / 3 |
| K05_r1c5 | 3 | 107.2874109 | -6.7494500 | 0.56541 | 0.052264 | 0.4 / 0.003 | - | 3 / 3 |
| K05_r2c1 | 3 | 107.2870497 | -6.7495421 | 0.57224 | 0.049508 | 0.4 / 0.003 | - | 3 / 3 |
| K05_r2c2 | 3 | 107.2871401 | -6.7495417 | 0.46087 | 0.025385 | 0.4 / 0.003 | - | 3 / 3 |
| K05_r3c1 | 3 | 107.2870501 | -6.7496325 | 0.45455 | 0.023759 | 0.4 / 0.003 | - | 3 / 3 |
| K05_r4c2 | 3 | 107.2871409 | -6.7497225 | 0.40357 | 0.021575 | 0.4 / 0.003 | - | 3 / 3 |
| K06_r3c5 | 3 | 107.2753535 | -6.7232931 | 0.40346 | 0.065041 | 0.4 / 0.02 | - | 3 / 99 |
| K06_r5c1 | 3 | 107.2749927 | -6.7234756 | 0.48462 | 0.044405 | 0.4 / 0.02 | - | 3 / 3 |
| K07_r1c3 | 3 | 107.2893924 | -6.7478137 | 0.47138 | 0.024690 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r2c3 | 3 | 107.2893929 | -6.7479041 | 0.52235 | 0.041414 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r3c2 | 3 | 107.2893029 | -6.7479949 | 0.45257 | 0.026042 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r3c3 | 3 | 107.2893933 | -6.7479945 | 0.59809 | 0.059244 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r4c2 | 3 | 107.2893033 | -6.7480853 | 0.47103 | 0.028804 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r4c3 | 3 | 107.2893937 | -6.7480849 | 0.45275 | 0.038717 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r4c5 | 3 | 107.2895746 | -6.7480840 | 0.46943 | 0.037984 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r5c2 | 3 | 107.2893037 | -6.7481757 | 0.47801 | 0.030063 | 0.4 / 0.003 | - | 3 / 3 |
| K07_r5c5 | 3 | 107.2895750 | -6.7481744 | 0.44852 | 0.022066 | 0.4 / 0.003 | - | 3 / 3 |

Threshold OOF dipelajari hanya dari latih tiap fold dan dicatat pada tabel. Kasus pada validasi dapat berbeda dari peta hasil fit ulang; nilai full_development_rule_positive disimpan terpisah.
Pada data ini, 2 kasus memiliki keputusan aturan berbeda antara OOF dan fit ulang. G03 gagal FAI>0,02 pada fold 1; kedua piksel lolos aturan akhir FAI>0,003. G07 gagal NDVI>0,4. Perbedaan ini bukan perubahan label.

## Ketidakcocokan model C empat kelas

Audit utama berisi 30 ketidakcocokan aturan indeks. Di seluruh sampel pengembangan ada 4 ketidakcocokan C terhadap label sementara. Sebagian dapat bertumpang tindih dengan kasus indeks. Tabel berikut mencegah pencampuran jumlah kesalahan antar tahap.

| ID | Label usulan | C OOF | Review | Lon | Lat |
|---|---:|---:|---:|---:|---:|
| K08_r2c1 | 3 | 1 | 99 | 107.2701986 | -6.7230459 |
| G05_r4c4 | 2 | 3 | 99 | 107.3250493 | -6.7545144 |
| G05_r5c4 | 2 | 3 | 99 | 107.3250497 | -6.7546048 |
| G07_r5c5 | 2 | 3 | 99 | 107.2820278 | -6.7584239 |

## Kelayakan rujukan

Pencarian katalog khusus footprint kasus: status **metadata_checked**, kelengkapan pagination=True. Metadata katalog dibaca tanpa mengunggah atau menghubungi pihak lain. Tidak ada label baru yang diterima.

- Item `Copernicus_DSM_COG_10_S07_00_E107_00_DEM` (cop-dem-glo-30), tanggal `2021-04-22T00:00:00Z`, gsd `30`: elevation_not_optical_reference. Footprint metadata mencakup 30 piksel kasus; cakupan metadata belum membuktikan piksel optik valid.
- [PJT II — daftar informasi publik, program kegiatan 2025](https://www.jasatirta2.co.id/informasi-publik/detail/daftar-informasi-publik): Primary public listing provides a 2025 program document link. Earlier direct PDF path returned 404; web download could not be parsed and direct bounded inspection exceeded 20MB before full-text verification. Indexed census wording remains an unverified lead, not pixel evidence. Status: lead_only; needs primary full-text and georeferenced dataset check.
[Dokumentasi katalog OAM](https://docs.imagery.hotosm.org/usage/using-imagery/). Rincian respons dan pagination disimpan pada [katalog rujukan](katalog_rujukan.json). Pencarian publik umum sebelumnya tetap tercatat di catatan sumber proyek.

## Keputusan label dan evaluasi akhir

**FAKTA:** Tidak ada perubahan label, model, threshold, pembagian, skor validasi atau TIFF sumber. Seluruh kolom review_label/reference_source tetap kosong. Peninjauan citra sumber yang sama bukan validasi eksternal.

**STATUS:** Evaluasi akhir independen belum dapat dijalankan. Label usulan belum final, rujukan uji Saguling/Jatiluhur belum tersedia, dan domain bertanggal belum diterima. Kasus yang dipilih karena kesalahan tidak boleh dipakai untuk mengklaim akurasi seluruh waduk.

Urutan setelah rujukan tersedia: pastikan tanggal/penyedia dan cakupan valid per lokasi; lakukan penilaian independen per piksel dan rekonsiliasi; pertahankan ambigu bila objek tidak jelas; tentukan sampel evaluasi baru tanpa melihat kesalahan/prediksi; kunci seluruh konfigurasi; nilai precision/recall/F1 gulma, alarm palsu keramba/keruh, serta cakupan dan abstensi dengan penyebut lengkap. Jika rujukan tetap tidak tersedia, kesimpulan akhir dibatasi pada eksperimen eksploratif ini.

Mengubah label atau memilih parameter berdasarkan kasus audit merupakan pengembangan. Evaluasi akhir kemudian membutuhkan sampel independen yang tidak ikut keputusan tersebut. Keramba tetap ungu tanpa bounding box; kisi pada lembar analisis hanya menunjukkan sampel.

## Reproduksi dan integritas

```powershell
python -m scripts.analisis_kesalahan
```

Gunakan --perbarui-rujukan untuk memperbarui metadata katalog secara daring. Tanpa opsi itu, snapshot katalog yang sama dipakai. Model OOF dihitung ulang di memori dengan konfigurasi yang sudah terkunci, lalu prediksi dan flag dicocokkan dengan hasil tersimpan. Hash sumber, label, model, konfigurasi dan pembagian sebelum/sesudah harus sama. Berkas hasil audit ditimpa di tempat pada pengulangan.
