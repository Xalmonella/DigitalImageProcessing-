# Laporan pelaksanaan tubes

Diperbarui 20 November 2026. Revisi pengembangan pada label sementara. Hasil belum menjadi akurasi akhir atau label rujukan independen.

## Hasil revisi dan keputusan

**FAKTA:** Pembanding Random Forest telah dilatih dan diuji pada sampel serta empat bagian spasial yang sama. Pemilihan dari Cirata 2025 mempertahankan regresi logistik multinomial L2 untuk B dan C. Model C tidak diganti hanya karena ada model yang lebih kompleks.

**FAKTA:** Aturan demonstrasi yang dipelajari dari Cirata 2025 adalah NDVI > 0.4 DAN FAI > 0.003. Grid dan kriteria dipilih sebelum perbandingan; angka ini bukan ambang universal. Pada setiap validasi luar, threshold dipelajari ulang hanya dari bagian latih.

**FAKTA:** Peta menyimpan prediksi mentah dan keluaran dengan flag review secara terpisah. Skor kelas maksimum <0,70, selisih dua skor terbesar <0,15, fitur di luar envelope latih, atau ketidaksepakatan B/C memberi flag review. Skor tersebut belum dikalibrasi sebagai probabilitas benar. Nilai 99 pada keluaran review tidak dihitung sebagai kelas objek.

**ASUMSI:** Ambang hasil pengembangan dan flag review dapat membatasi alarm palsu pada kondisi yang belum terwakili. **PERLU VERIFIKASI:** Label independen, generalisasi antarwaduk, gulma lemah yang terlewat, dan cakupan yang hilang. Tidak ada perbaikan akurasi lapangan yang diklaim.

## Data dan pemilihan model

Label usulan Cirata 2025 tetap 800 piksel: 75 ambigu dikeluarkan dan 725 belum menjadi ground truth final. Irisan B/C tetap 722 piksel (197 jernih, 200 keruh, 150 gulma, 175 keramba) dalam 19 kelompok spasial. Sampel serta pembagian lama dikunci; tidak ada label baru dari indeks, prediksi, atau persetujuan visual sementara.

Dua ratus piksel keruh hanya berada dalam dua kelompok spasial. Pemilihan keluarga model dilakukan pada validasi kelompok bagian dalam. Jika satu bagian latih dalam kehilangan kelas, pemilihan tidak dianggap lengkap dan dipakai cadangan LR tetap. Pada hasil ini, bagian luar 0 dan 1 memakai cadangan tersebut. Angka piksel tidak menggantikan jumlah kelompok independen.

LR: standardisasi dan bobot kelas dari latih saja, lambda=1, solver Newton berperedam. RF: 64 pohon, kedalaman maksimum 6, minimal 5 sampel daun, max_features=sqrt, bobot kelas seimbang dan seed 42. Kuantisasi B8 16 tingkat, persentil 1-99 latih tiap bagian, jendela 5x5/50 m, pasangan horizontal/vertikal jarak satu piksel. Tidak ada parameter yang dipilih dari kasus Cirata 2026 atau hasil Saguling/Jatiluhur.

B memiliki enam band SR, NDVI dan FAI (8 fitur). C menambah contrast, dissimilarity, homogeneity, dan simpangan baku lokal B8 terkuantisasi (12 fitur); simpangan baku bukan fitur GLCM. Kedua konfigurasi memakai sampel valid bersama.

Metode mengacu pada [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [validasi tersarang](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) dan [pencegahan kebocoran data](https://scikit-learn.org/stable/common_pitfalls.html). RF dilatih dengan scikit-learn; koefisien LR dan pohon RF disimpan dalam satu model JSON yang dapat dimuat tanpa pickle.

## Perbandingan pada label sementara

| Kandidat tetap | Precision gulma | Recall gulma | F1 gulma | Keramba → gulma | Keruh → gulma |
|---|---:|---:|---:|---:|---:|
| LR_B | 0.9795 | 0.9533 | 0.9662 | 3/175 | 0/200 |
| LR_C | 1.0000 | 0.9800 | 0.9899 | 0/175 | 0/200 |
| RF_B | 0.9533 | 0.9533 | 0.9533 | 7/175 | 0/200 |
| RF_C | 0.9735 | 0.9800 | 0.9767 | 1/175 | 3/200 |

Angka kandidat tetap membandingkan keluarga model pada bagian luar yang sama. Kinerja prosedur pemilihan tersarang dicatat terpisah di JSON; keluarga terpilih dapat berbeda antarbagian. Label awal dipilih melalui aturan spektral sehingga seluruh skor berpotensi optimistis. Belum ada label evaluasi independen Saguling/Jatiluhur.

### Demonstrasi dua indeks sebelum morfologi

| Aturan | Precision | Recall | F1 | Keramba ikut positif | Keruh ikut positif | Gulma terlewat |
|---|---:|---:|---:|---:|---:|---:|
| NDVI>0, FAI>0,003 | 0.4777 | 1.0000 | 0.6466 | 161/175 | 3/200 | 0/150 |
| Threshold dipelajari dari latih tiap bagian | 0.8529 | 0.9667 | 0.9062 | 25/175 | 0/200 | 5/150 |

Peningkatan aturan indeks dibayar dengan tutupan target yang terlewat. Angka ini menghitung klasifikasi biner pada sampel sementara sebelum morfologi; jangan menyamakannya dengan hitungan luas peta atau akurasi empat kelas. Aturan ini merupakan adaptasi proyek, bukan reproduksi A/Pu tiga indeks.

### Keluaran yang memerlukan review

| Konfigurasi terpilih tersarang | Cakupan diterima | Recall gulma terhadap seluruh rujukan sementara | Gulma berstatus review |
|---|---:|---:|---:|
| B | 460/722 (63.7%) | 0.8600 | 21/150 |
| C | 465/722 (64.4%) | 0.8800 | 18/150 |

Recall pada tabel ini tetap menggunakan seluruh piksel gulma rujukan sementara, termasuk yang ditahan untuk review. Metrik pada bagian diterima saja ada di JSON dan tidak boleh dipakai menyembunyikan kehilangan cakupan. Banyak area menjadi ambigu; keluaran ini belum siap disebut peta final.

## Domain, tampilan dan penyimpanan

Domain OSM belum merupakan batas genangan bertanggal. Pada skenario jendela penuh di dalam domain, hanya satu piksel keruh tersisa; satu bagian tidak dapat dilatih empat kelas. Skenario tersebut tetap diagnosis kegagalan domain dan tidak dipakai memilih model utama.

Model peta dilatih ulang pada 722 piksel Cirata 2025 sementara, kemudian konfigurasi/model dikunci sebelum penerapan pada pengamatan lain. Cirata 2026 sudah menjadi kasus diagnosis yang diketahui; bukan pengujian akhir buta. Tidak ada klaim akurasi transfer.

Satu TIFF prediksi per pengamatan diperbarui di tempat: band 1-2 baseline LR B/C, 3 flag OSM, 4 zona objek lain, 5-6 kandidat model terpilih B/C, 7-8 prediksi yang lolos flag review, 9-10 bit alasan review B/C. Bit 1=skor rendah, 2=selisih rendah, 4=di luar envelope latih, 8=B/C berbeda, 16=zona objek lain, 32=masukan/lingkungan tidak valid. Flag bukan jaminan mendeteksi semua kesalahan.

Keramba ditampilkan ungu, gulma hijau, jernih optik biru dan keruh cokelat; 99 abu. Tidak ada bounding box keramba. Zona pola persegi besar Cirata 2025 tetap flag konservatif untuk review; mencakup air sela dan belum menjadi delineasi panel surya terverifikasi.

TIFF PCD mempertahankan empat band diagnosis lama dan menambah band 5 aturan terpelajar, 6 kandidat gulma model C mentah, 7 alarm gulma yang didukung model C dan aturan. Nilai 255 pada band alarm berarti review/tidak teramati, bukan ketiadaan gulma. Konflik model positif gulma tetapi aturan tidak terpenuhi ditahan untuk review. Morfologi lama tetap pembanding dan tidak mengubah kelas ML.

Batas usulan cyan tetap diagnosis kartografis dengan aturan lama yang tercatat, tidak diam-diam diubah agar mengikuti prediksi baru. Gambar domain/PCD sekarang membandingkan sinyal lama, kandidat revisi, dan peta dengan review secara terpisah. Overlay kandidat memakai aturan latih DAN model C mentah gulma, serta ungu untuk model C mentah keramba. Kandidat ini dapat salah; kolom review memperlihatkan kehilangan cakupan. Bagian tidak diwarnai bukan bukti bebas gulma.

## Review manusia dan rujukan

Pengguna belum dapat memastikan 75 piksel prioritas dan calon sampel waduk lain karena blur. Area barat laut Cirata diidentifikasi pengguna sebagai keramba dengan sebagian campuran gulma. Ini keterangan area, belum label murni setiap piksel. Hasil pemeriksaan area biru diterima sementara, bukan pengesahan kelas jernih/keruh.

Pencarian rujukan publik terbaru belum menghasilkan rujukan berpeta/tanggal sesuai yang diterima sebagai label baru. Ini batas hasil pencarian yang dilakukan, bukan pernyataan bahwa data tersebut tidak ada.

- [ESA GDA — floating solar planning in Indonesia](https://gda.esa.int/story/understanding-the-planning-challenges-for-floating-solar-pv-in-indonesia/): Figure 6 shows Google Earth/Maxar cage examples; exact acquisition dates/ready georeferenced pixel labels are not supplied for those left examples. The dated 2024-09-01 right panel is a Sentinel-2 classification. Status: context only; no new accepted label.
- [Planet Snapshots — Saguling SkySat](https://learn.planet.com/Snapshots-05-25-23.html): Provider caption identifies Saguling SkySat on 14 March 2020. Date differs from the project observation of 24 July 2025; a georeferenced label set for the project dates is not provided on the checked page. Status: higher-resolution visual context, temporally unsuitable as 2025 ground truth.
- [Chuzaimah et al. — Saguling water hyacinth](https://journals.unpad.ac.id/akuatika-indonesia/article/view/57350): Primary abstract describes Sentinel-2 2019-2023 and PlanetScope natural-color comparison. Project dates 2025/2026 and accepted georeferenced sample labels are not supplied by the checked abstract. Status: method/reference lead; no accepted 2025 labels.
- [BRIN/Satu Data — water quality in cascade reservoirs](https://data.go.id/dataset/dataset/water-quality-profiles-and-the-reservoir-utilization-with-special-references-to-jatiluhur-cirat): Primary catalog description gives survey dates July 2014, March 2015 and September 2015, with a 2015 proceedings reference. This is not contemporaneous high-resolution imagery for four-class project labels. Status: context only; not a pixel reference.
- [KKP — Cirata cage distribution from ALOS AVNIR-2](https://ejournal-balitbang.kkp.go.id/index.php/jra/article/download/2506/2044): Primary paper text describes images from 27 June and 27 September 2008 and a field visit on 17 April 2009. Search publication timestamp is not the image date. Status: historical method/context; unsuitable as 2025/2026 labels.

### Kasus area biru 2026

Dua tanda screenshot dipetakan secara perkiraan dan bukan area yang sama. Kontur putih adalah bagian tertutup tanda panel tengah; kuning adalah oval panel kanan. Data 2025 pada footprint sama hanya perbandingan, tidak memindahkan label lintas tanggal.

| Area | Piksel ketat | Hijau lama sesudah opening | Sinyal threshold latih | Alarm revisi positif | Alarm review/tidak pasti |
|---|---:|---:|---:|---:|---:|
| Kontur putih | 3773 | 1571 | 0 | 0 | 0 |
| Kontur kuning | 2296 | 2296 | 1400 | 26 | 2069 |

**ASUMSI:** Kontur putih lebih konsisten dengan air terbuka dan penanda lama merupakan kandidat positif palsu. **PERLU VERIFIKASI:** Jernih versus keruh; raw B/C lama memprediksi keruh. Mengurangi hijau tidak membuktikan air jernih, keselamatan air atau kebenaran model. Kontur kuning memiliki respons vegetasi lebih kuat dan konteks berpola sehingga tidak diterima seluruhnya sebagai air jernih.

Bahan visual: [peta perbandingan Cirata 2025](cirata_20250505_perbandingan_B_C.png), [domain/PCD Cirata 2026](../review_tubes/cirata_20260622_review_domain_dan_pcd.png), [area biru](../review_tubes/cirata_20260622_area_biru_review.png), dan [konteks keramba](../review_tubes/cirata_keramba_baratlaut_review.png).

## Verifikasi dan reproduksi

Pemeriksaan ML terbaru: 18 tes, lulus=True. Pemeriksaan numerik, serialisasi RF, kebocoran pembagian/kuantisasi, abstensi, metadata peta, label ambigu dan pembandingan pada sampel sama merupakan pemeriksaan implementasi, bukan validasi identitas objek.

```powershell
python -m scripts.eksperimen_ml_tubes
python -m scripts.siapkan_review_tubes
python -m scripts.verifikasi_area_pengguna
python -m scripts.periksa_ml_tubes
```

Lingkungan Python 3.12 mengikuti requirements.txt dan README. Sumber, label dan konfigurasi dikaitkan dengan hash. Model, laporan, peta dan metadata diperbarui pada berkas acuan yang sama. Label ambigu tidak dipromosikan otomatis; tidak ada pengunduhan ulang TIFF masukan.

**PERLU VERIFIKASI LANJUT:** Domain bertanggal, rujukan resolusi lebih tinggi yang sesuai waktu/lokasi, kelas keruh/jernih, campuran keramba–gulma, kondisi glint, akurasi independen dan keterwakilan kelompok. Awan tebal tetap tidak teramati. Tidak ada klaim spesies, toksin, keamanan air atau prediksi kematian ikan.

## Analisis kasus per piksel

**FAKTA:** Audit aturan indeks mencakup 25 piksel keramba dan 5 piksel gulma. C OOF tetap menghasilkan kelas keramba pada 25 kasus indeks keramba dan gulma pada 4 kasus indeks gulma. Dengan demikian, ketidakcocokan indeks bukan jumlah kesalahan ML yang sama.

Lembar konteks, koordinat, nilai indeks, threshold fold dan skor OOF tersimpan dalam [analisis kesalahan](../analisis_kesalahan/ANALISIS_KESALAHAN.md). CSV dan GeoJSON berisi 30 footprint piksel untuk diagnosis, bukan label final atau 30 objek keramba. Tidak ada perubahan pada model/label dari audit ini.

## Anotasi visual manual

**FAKTA:** 10 area contoh Cirata 5 Mei 2025 telah didigitasi secara visual dari RGB/NIR/SWIR sumber. Jumlah piksel terpilih 2645; model dan label aktif tidak diubah. Review pengguna dicatat terpisah; anotasi tidak berasal dari keluaran indeks/ML dan bukan validasi eksternal.

Gambar asli dan anotasi berwarna tersedia dalam [lembar anotasi manual](../review_tubes/ANOTASI_MANUAL.md). Area di luar geometri belum dilabeli; 99 berarti ambigu/objek lain, 255 pada mask berarti belum dilabeli. Peninjau telah melihat riwayat label/peta proyek, sehingga tidak diklaim sebagai penilaian buta.

Tanggapan pengguna tercatat pada 10 area; pengguna menyebut kelas pada 7 area. Label visual diterima: M01, M02, M05, M06, M07, M08, M09. Penilaian yang masih ditahan untuk rekonsiliasi: M03, M04. M03/M04 belum terkonfirmasi. Rincian alasan ada pada lembar manual; penyebutan kelas oleh pengguna tidak otomatis menetapkan kelas murni setiap piksel.

Identitas objek lain yang dikonfirmasi pengguna: M10. M10 telah dikonfirmasi sebagai PLTS dan tetap dikeluarkan dari empat kelas dengan kode 99; bukan sampel keramba.

Peninjauan ulang 20 November dan penegasan pengguna menerima M09 sebagai kelas operasional area keramba (3), dengan catatan campuran struktur/air/vegetasi pada piksel. M10 dikonfirmasi pengguna sebagai PLTS terapung, selaras dengan bentuk, skala dan konteks sumber resmi. M10 dikeluarkan dari empat kelas sebagai objek lain (99). M03/M04 ditahan sebagai 99: warna pucat belum memisahkan kekeruhan dari pengaruh dasar dangkal; perbandingan dua tanggal dan studi batimetri tidak menyediakan konfirmasi pada lokasi/waktu tersebut. Statistik band mendukung interpretasi setelah digitasi, bukan threshold label. Bukti dan batas kesimpulan tersedia di lembar manual.
