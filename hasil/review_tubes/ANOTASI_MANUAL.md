# Anotasi visual manual Cirata 5 Mei 2025

Anotasi ini dibuat dengan memilih dan mendigitasi geometri secara visual dari citra yang sudah ada. Ini bukan keluaran ML atau aturan indeks. Skrip hanya menggambar ulang keputusan yang telah dibuat.

**Status:** anotasi visual AI beserta review pengguna. 7 area diterima sebagai label visual untuk penyusunan dataset; 1 objek lain sudah dikonfirmasi identitasnya. Model dan dataset pelatihan aktif belum diganti.

**FAKTA:** 10 area contoh dipilih secara purposif dari satu citra, dengan 2645 piksel terpilih. Ini bukan peta seluruh waduk atau sampel akurasi acak/independen. M03/M04 berasal dari sistem inlet yang sama dan belum dikonfirmasi keruh.

**ASUMSI:** penampakan yang diuraikan per area mendukung kelas usulan. Keyakinan visual bersifat kualitatif; bukan probabilitas model atau ukuran akurasi.

**PERLU VERIFIKASI PADA BAGIAN TERBUKA:** kelas yang belum disepakati, campuran pada piksel dan konflik interpretasi objek. Kejernihan dan kekeruhan adalah tafsir optik; tidak mengukur mutu air. Kelas alga/gulma tidak menentukan spesies.

**FAKTA REVIEW PENGGUNA:** 10 area telah mendapat tanggapan; pengguna menyebut kelas pada 7 area. Label visual diterima: M01, M02, M05, M06, M07, M08, M09. Identitas objek lain dikonfirmasi: M10. Penilaian kelas piksel yang masih ditahan: M03, M04. Pernyataan identitas area dipisahkan dari keputusan kelas piksel yang dipakai.

Lembar air dan keramba/PLTS menyediakan RGB yang diperjelas memakai gamma 0,5 untuk menanggapi gambar gelap. Kolomnya: RGB asli, RGB diperjelas, NIR, lalu RGB diperjelas dengan anotasi. Perubahan tampilan tidak mengubah reflektansi, geometri atau detail sensor. Perbandingan lintas tanggal di bawah memakai rentang tetap yang terpisah dan ditulis pada gambar.

**Cara membaca warna:** warna anotasi hanya berlaku di dalam poligon bergaris pada kolom paling kanan. Hijau pada RGB sumber merupakan warna citra, bukan label tambahan. NIR/SWIR adalah komposit warna semu. M09 beranotasi ungu sebagai keramba; M03/M04 dan M10 abu-abu karena belum pasti atau objek lain.

## Peninjauan ulang 20 November 2026

Perbandingan berikut memakai skala fisik yang sama untuk M09 dan M10. Nomor 1-13 pada konteks M10 adalah hitungan visual bidang besar, bukan deteksi otomatis. RGB diterangkan dari intensitas float sebelum kuantisasi 8-bit agar penguatan bayangan tidak memperbesar artefak kuantisasi tampilan lama.

![Perbandingan M09 dan M10 pada skala sama](cirata_20250505_perbandingan_M09_M10.png)

**M09:** pengguna menegaskan keramba. Susunan struktur mendukung identitas tersebut, sehingga kelas operasional area keramba (3) diterima. Variasi NIR dan kandidat vegetasi tetap dicatat sebagai campuran penutup; penerimaan label area tidak menyatakan seluruh material setiap piksel merupakan struktur keramba.

**M10:** identitas PLTS sudah dikonfirmasi pengguna setelah peninjauan bentuk, skala dan konfigurasi 13 bidang besar. M10 dikeluarkan dari pelatihan empat kelas sebagai objek lain (kode 99). Konfirmasi ini menetapkan identitas objek pada gambar; batas resmi operator belum dipetakan.

Keterangan resmi ESDM menyebut 13 pulau panel PLTS Cirata. Masdar menyatakan fasilitas sudah diresmikan pada November 2023, sebelum pengamatan ini. Bukti tersebut mendukung identitas fasilitas, tidak menyediakan kelas atau batas tepat setiap piksel.

| Area | Putusan peninjauan ulang |
|---|---|
| M01-M02 | Label visual jernih optik dipertahankan; bukan pengukuran mutu air. |
| M03-M04 | Kelas keruh ditarik; 99, belum pasti keruh/dasar dangkal. Tidak masuk label pelatihan. |
| M05-M06 | Alga/gulma diterima melalui konfirmasi pengguna; spesies tidak ditentukan. |
| M07-M08 | Keramba diterima melalui konfirmasi pengguna; piksel dapat mencakup air sela. |
| M09 | Keramba (3) diterima setelah penegasan pengguna; catatan campuran penutup tetap. |
| M10 | Identitas PLTS dikonfirmasi pengguna; objek lain, dikeluarkan dari empat kelas (99). |
 
### Pemeriksaan respons NIR pada geometri yang sama

Angka berikut adalah reflektansi B8 yang diukur setelah geometri manual dipilih. Statistik hanya pendukung interpretasi, bukan threshold pembuat label atau ukuran akurasi.

| Area | B8 minimum | B8 median | B8 P90 | B8 maksimum |
|---|---:|---:|---:|---:|
| M01 | 0.0001 | 0.0022 | 0.0030 | 0.0212 |
| M02 | 0.0025 | 0.0053 | 0.0110 | 0.0221 |
| M03 | 0.0134 | 0.0183 | 0.0299 | 0.0762 |
| M04 | 0.0040 | 0.0066 | 0.0088 | 0.0108 |
| M05 | 0.2563 | 0.3686 | 0.3908 | 0.4462 |
| M06 | 0.0456 | 0.3736 | 0.4008 | 0.4189 |
| M07 | 0.0072 | 0.0254 | 0.0378 | 0.0862 |
| M08 | 0.0087 | 0.0278 | 0.0442 | 0.0695 |
| M09 | 0.0001 | 0.0173 | 0.1115 | 0.3144 |
| M10 | 0.0482 | 0.0543 | 0.0611 | 0.0780 |

Median M09 yang rendah tidak meniadakan vegetasi: rentang di dalam poligon besar, sehingga median saja dapat menyembunyikan bercak kecil. P1/P2 pada gambar adalah titik sumber yang diperiksa, bukan kelas yang dihasilkan otomatis.

### Koreksi pada anotasi M03

Poligon usulan keruh M03 sebelumnya memasukkan bercak bersinyal vegetasi. Ini kekeliruan batas anotasi awal; batas dipersempit berdasarkan peninjauan RGB/NIR sumber. Riwayat simpul dan alasan revisi disimpan pada GeoJSON. Kelas keruh kemudian ditarik menjadi 99 karena pengaruh dasar belum tersingkirkan. Tanggapan lama tetap sebagai riwayat.

![Batas lama dan koreksi M03](cirata_20250505_koreksi_M03.png)

### Pemeriksaan khusus M03/M04: keruh atau dasar dangkal

**FAKTA:** poligon dan piksel yang sama diperiksa pada citra 5 Mei 2025 dan 22 Juni 2026. Kedua tanggal lolos mask kualitas ketat pada seluruh inti M03/M04. RGB dan komposit NIR ditampilkan dengan rentang tetap antartanggal; warna semu bukan kelas. Lolos mask kualitas tidak membuktikan identitas objek.

![Perbandingan air pucat pada dua tanggal](cirata_20250505_verifikasi_air_pucat.png)

**ASUMSI YANG MASIH TERBUKA:** dasar dangkal berwarna terang/hijau maupun bahan tersuspensi dapat memengaruhi warna air; keduanya dapat terjadi bersamaan. Air gelap atau NIR rendah tidak otomatis membuktikan air dalam/jernih.

| Area | B8 median 2025 | B8 median 2026 | Temuan dan batas kesimpulan |
|---|---:|---:|---|
| M03 | 0.0183 | 0.3604 | Kelas keruh ditarik menjadi 99. Pada inti yang sama, B8 median berubah dari 0,0183 (2025) menjadi 0,3604 (2026), konsisten dengan respons vegetasi pada 2026. Penyebab warna pucat 2025 belum terpisah antara dasar dangkal, partikel dan faktor optik lain. |
| M04 | 0.0066 | 0.0722 | Kelas keruh ditarik menjadi 99. Air pada inti yang sama lebih terang pada 2026, tetapi perubahan kedalaman/dasar dan bahan tersuspensi belum dapat dipisahkan. Tidak ada kedalaman atau kekeruhan terukur khusus poligon ini. |

**FAKTA RUJUKAN:** studi sonar Cirata oleh Wijayanti dkk. (2025), Tabel 1, memuat 22 titik (2,1-45,9 m). Seluruh poligon M03/M04 berada di selatan lintang titik paling selatan yang dilaporkan (-6,770611111). Peta studi menggunakan kriging; warna peta pada lokasi ini tidak dianggap pengukuran kedalaman langsung. Tanggal ukur yang cocok dengan 5 Mei 2025 tidak tersedia. Tanda bujur titik 5-22 tercetak negatif; tidak dikoreksi diam-diam untuk menetapkan kedalaman terdekat.

**PUTUSAN / PERLU VERIFIKASI:** M03/M04 belum terkonfirmasi sebagai keruh maupun dangkal. Keduanya kode 99 dan tidak disetujui untuk pelatihan. Untuk menyelesaikan dua kasus ini dibutuhkan bukti setempat yang membedakan pengaruh dasar/kedalaman dari kondisi air pada waktu yang sesuai; pemeriksaan area lain tetap dapat berjalan. Tidak dihitung kedalaman atau NTU dari warna RGB.

- [USGS / Kim dkk. (2024), Physics-based satellite-derived bathymetry](https://www.usgs.gov/publications/physics-based-satellite-derived-bathymetry-sdb-using-landsat-oli-images): Sinyal optik air dangkal bergantung pada sifat optik air, pantulan dasar dan kedalaman. Batas bukti: Dasar metode; bukan pengukuran kedalaman/kekeruhan pada M03 atau M04.
- [Wijayanti dkk. (2025), Bathymetry Mapping and Simulation of Water Level in Cirata Reservoir Using Dual Beam Sonar](https://doi.org/10.29303/jppipa.v11i2.10167): 22 titik sonar, kedalaman 2,1-45,9 m; metode kriging. Tabel 1 / halaman PDF 5 dan peta titik halaman PDF 3 diperiksa. Batas bukti: M03/M04 berada di selatan rentang lintang titik ukur. Tanggal ukur yang sesuai citra 5 Mei 2025 tidak tersedia; tahun terbit bukan tanggal ukur. Tanda bujur titik 5-22 tercetak negatif dan tidak dikoreksi diam-diam.
  Salinan sumber: [PDF lokal](../../reference/cirata_batimetri_2025.pdf).

Rincian angka, rentang tampilan dan hash sumber ada di [rekaman pemeriksaan](verifikasi_air_pucat.json).

### Rujukan khusus identitas dan bentuk

- [ESDM, siaran pers 12 September 2024](https://www.esdm.go.id/id/media-center/arsip-berita/gaungkan-transisi-energi-kementerian-esdm-gelar-forum-bersama-humas-pemerintah): PLTS Terapung Cirata terdiri dari 13 pulau panel. Batas bukti: Mendukung identitas konfigurasi fasilitas; bukan footprint resmi atau label tiap piksel.
- [Masdar, peresmian PLTS Cirata 9 November 2023](https://masdar.ae/en/news/newsroom/president-of-indonesia-inaugurates-): Fasilitas PLTS terapung di Cirata telah diresmikan sebelum citra 5 Mei 2025. Batas bukti: Tidak menyediakan label piksel atau tanggal foto referensi yang sama dengan citra.
- [ESA GDA, contoh morfologi keramba Cirata](https://gda.esa.int/story/understanding-the-planning-challenges-for-floating-solar-pv-in-indonesia/): Contoh keramba berupa elemen kecil berulang yang dipisahkan air dan dapat berdampingan dengan vegetasi. Batas bukti: Contoh bentuk/konteks, bukan pengesahan kelas piksel M09; tanggal tiap foto contoh tidak tersedia.

## Gambar yang perlu ditinjau

![Lokasi anotasi](cirata_20250505_lokasi_anotasi_manual.png)

### Air jernih optik

![Kelompok tampilan 0](cirata_20250505_anotasi_manual_0.png)

### Air pucat: keruh atau dasar dangkal belum terpisah

![Kelompok tampilan 1](cirata_20250505_anotasi_manual_1.png)

### Alga/gulma

![Kelompok tampilan 2](cirata_20250505_anotasi_manual_2.png)

### Keramba

![Kelompok tampilan 3](cirata_20250505_anotasi_manual_3.png)

### PLTS: objek di luar 4 kelas

![Kelompok tampilan 99](cirata_20250505_anotasi_manual_99.png)

## Alasan setiap anotasi

### M01 — Air jernih optik

- **FAKTA:** Permukaan gelap relatif seragam di antara titik/struktur kecil; inti dipilih menjauhi titik terang.
- **ASUMSI:** Inti ini ditafsirkan sebagai air terbuka relatif jernih secara optik.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 209; lolos kualitas ketat: 209; dalam domain OSM kandidat: 209. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi M01/M02 sebagai air jernih optik.
- Pernyataan: untuk gambar pertama benar
- Klarifikasi lokasi/kepastian: M01–M02 — air jernih pada tautan pertama
- Kelas yang disebut pengguna: 0; cakupan: shown_annotation_areas_visual_optical_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Dipertahankan sebagai label visual air terbuka relatif jernih; respons NIR rendah dan tidak terlihat tutupan rapat pada inti.

### M02 — Air jernih optik

- **FAKTA:** Inti perairan gelap tanpa hamparan hijau jelas, di antara deretan struktur dan bercak hijau; inti dipilih menjauhi keduanya.
- **ASUMSI:** Area inti merupakan air terbuka relatif jernih secara optik.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 285; lolos kualitas ketat: 285; dalam domain OSM kandidat: 285. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi M01/M02 sebagai air jernih optik.
- Pernyataan: untuk gambar pertama benar
- Klarifikasi lokasi/kepastian: M01–M02 — air jernih pada tautan pertama
- Kelas yang disebut pengguna: 0; cakupan: shown_annotation_areas_visual_optical_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Dipertahankan sebagai label visual air terbuka relatif jernih; inti dipisahkan dari struktur dan tutupan hijau yang terlihat.

### M03 — Belum pasti / objek di luar 4 kelas

- **FAKTA:** Inti revisi berada pada air pucat di alur masuk; batas lama yang mencakup bercak NIR kuat di atas-kanan sudah dikeluarkan.
- **ASUMSI:** Bahan tersuspensi maupun dasar dangkal berwarna terang/hijau dapat memengaruhi penampakan; keduanya dapat terjadi bersamaan.
- **STATUS/VERIFIKASI:** Belum dapat mengonfirmasi keruh ataupun dasar dangkal. Perlu bukti yang membedakan dasar/kedalaman dan kondisi air pada lokasi serta waktu ini; tidak digunakan sebagai label keruh.
- Piksel terpilih: 101; lolos kualitas ketat: 101; dalam domain OSM kandidat: 0. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Belum dikonfirmasi; pengguna mengusulkan kemungkinan dasar dangkal putih/hijau.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas belum dikonfirmasi; kode 99 menahan area ini dari label pelatihan.

- **TINJAU ULANG 2026-11-20:** Kelas keruh ditarik menjadi 99. Pada inti yang sama, B8 median berubah dari 0,0183 (2025) menjadi 0,3604 (2026), konsisten dengan respons vegetasi pada 2026. Penyebab warna pucat 2025 belum terpisah antara dasar dangkal, partikel dan faktor optik lain.

### M04 — Belum pasti / objek di luar 4 kelas

- **FAKTA:** Ada pita air lebih pucat di dalam perairan gelap, dengan tepi darat di sisi kanan konteks.
- **ASUMSI:** Variasi kekeruhan maupun pengaruh dasar dangkal mungkin menghasilkan pita pucat; warna saja belum memisahkannya.
- **STATUS/VERIFIKASI:** Belum dapat mengonfirmasi keruh ataupun dasar dangkal. M03/M04 masih satu sistem inlet, bukan dua lokasi uji independen.
- Piksel terpilih: 131; lolos kualitas ketat: 131; dalam domain OSM kandidat: 66. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Belum dikonfirmasi; pengguna mengusulkan kemungkinan dasar dangkal putih/hijau.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas belum dikonfirmasi; kode 99 menahan area ini dari label pelatihan.

- **TINJAU ULANG 2026-11-20:** Kelas keruh ditarik menjadi 99. Air pada inti yang sama lebih terang pada 2026, tetapi perubahan kedalaman/dasar dan bahan tersuspensi belum dapat dipisahkan. Tidak ada kedalaman atau kekeruhan terukur khusus poligon ini.

### M05 — Alga/gulma

- **FAKTA:** Hamparan hijau menyatu, bertekstur halus, dan memiliki respons merah/magenta kuat pada tampilan NIR; inti menjauhi celah gelap.
- **ASUMSI:** Hamparan ditafsirkan sebagai tutupan vegetasi terapung dalam kelas operasional alga/gulma.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 863; lolos kualitas ketat: 863; dalam domain OSM kandidat: 863. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi alga/gulma pada area ini.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas yang disebut pengguna: 2; cakupan: shown_annotation_areas_operational_visual_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Hamparan dan respons NIR kuat mendukung tutupan vegetasi; jenis dan kemurnian tiap piksel tidak ditetapkan.

### M06 — Alga/gulma

- **FAKTA:** Hamparan hijau dengan respons magenta NIR berada di antara deretan struktur dan celah air gelap; dipilih bagian tengah hamparan.
- **ASUMSI:** Bagian tengah tersebut merupakan tutupan vegetasi terapung.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 484; lolos kualitas ketat: 484; dalam domain OSM kandidat: 484. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi alga/gulma pada area ini.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas yang disebut pengguna: 2; cakupan: shown_annotation_areas_operational_visual_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Hamparan hijau di antara struktur didukung respons NIR kuat; batas terhadap keramba tetap usulan visual.

### M07 — Keramba

- **FAKTA:** Beberapa elemen sempit terang berada dalam susunan berulang di atas latar air; hanya jejak elemen terpilih diberi warna.
- **ASUMSI:** Jejak struktur kecil ditafsirkan sebagai keramba, didukung keterangan pengguna tentang konteks area barat laut.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 75; lolos kualitas ketat: 75; dalam domain OSM kandidat: 75. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi keramba pada area ini.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas yang disebut pengguna: 3; cakupan: shown_annotation_areas_operational_visual_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Jejak sempit berada pada susunan keramba; diterima sebagai label visual berdasarkan konfirmasi pengguna. Tiap piksel tidak diklaim seluruhnya struktur.

### M08 — Keramba

- **FAKTA:** Elemen terang memanjang mengikuti beberapa deret searah; terdapat pula titik hijau di sekitar deretan.
- **ASUMSI:** Elemen memanjang terpilih ditafsirkan sebagai bagian struktur keramba.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 24; lolos kualitas ketat: 24; dalam domain OSM kandidat: 24. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi keramba pada area ini.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas yang disebut pengguna: 3; cakupan: shown_annotation_areas_operational_visual_class; diterima untuk penyusunan dataset: True.
- **TINJAU ULANG 2026-11-20:** Elemen kecil searah mendukung struktur keramba; label visual diterima berdasarkan konfirmasi pengguna. Detail lebih terbatas daripada hamparan vegetasi besar.

### M09 — Keramba

- **FAKTA:** Bercak hijau berada di dalam susunan struktur kecil; respons NIR bervariasi kuat antarpiksel dalam poligon.
- **ASUMSI:** Kelas operasional area keramba dapat mencakup struktur, air sela dan vegetasi pada resolusi sumber.
- **STATUS/VERIFIKASI:** Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.
- Piksel terpilih: 113; lolos kualitas ketat: 113; dalam domain OSM kandidat: 113. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna menegaskan M09 keramba; label area diterima, catatan campuran tetap disimpan.
- Pernyataan: untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh
- Kelas yang disebut pengguna: 3; cakupan: shown_annotation_areas_operational_visual_class; diterima untuk penyusunan dataset: True.
- **REKONSILIASI:** Penegasan pengguna dan konteks sumber mendukung area keramba; kelas operasional diterima dengan catatan campuran penutup piksel.
- **TINJAU ULANG 2026-11-20:** Pengguna menegaskan M09 sebagai keramba. Diterima sebagai kelas operasional area keramba (3); variasi NIR dan kemungkinan vegetasi/air di dalam piksel tetap dicatat sebagai campuran penutup, bukan alasan membatalkan identitas keramba.

### M10 — Belum pasti / objek di luar 4 kelas

- **FAKTA:** Konteks memperlihatkan 13 bidang besar homogen; poligon M10 mengambil inti 300 x 120 m dari salah satu bidang.
- **ASUMSI:** Bentuk, skala dan konfigurasi konsisten dengan identitas PLTS yang dikonfirmasi pengguna.
- **STATUS/VERIFIKASI:** Identitas PLTS dikonfirmasi pengguna; dikeluarkan dari empat kelas sebagai objek lain. Batas resmi fasilitas belum dipetakan.
- Piksel terpilih: 360; lolos kualitas ketat: 360; dalam domain OSM kandidat: 360. Domain OSM belum menjadi kebenaran garis air.

- **TANGGAPAN PENGGUNA:** Pengguna mengonfirmasi M10 sebagai PLTS; objek di luar empat kelas.
- Pernyataan: ya M10 itu adalah PLTS. berarti untuk jawaban dan anotasi tersebut apakah anda sudah yakin dan terkonfirmasi?
- **IDENTITAS TERKONFIRMASI:** PLTS terapung; cakupan: identity_of_object_shown_in_M10_not_official_facility_boundary.
- **REKONSILIASI:** Perbedaan identitas diselesaikan: peninjauan sumber dan konfirmasi pengguna menyatakan PLTS. Kode 99 dipertahankan untuk objek di luar empat kelas; tidak digunakan sebagai label keramba.
- **TINJAU ULANG 2026-11-20:** Identitas PLTS terapung dikonfirmasi pengguna dan didukung 13 bidang besar homogen serta konteks resmi. Tetap 99 sebagai objek di luar empat kelas.

## Data anotasi dan integritas

Geometri WGS84 dan catatan per area: [GeoJSON usulan](../../dataset/label_sampel/cirata_20250505_anotasi_manual.geojson). Geometri ekspor mengikuti footprint piksel 10 m terpilih; simpul digitasi asli disimpan pada vertices_col_row. Ini tidak mengklaim ketelitian batas di bawah resolusi citra.
Mask berkoordinat: [cirata_20250505_mask_anotasi_manual.tif](cirata_20250505_mask_anotasi_manual.tif). Nilai 0/1/2/3 adalah kelas operasional, 99 adalah belum pasti/objek lain, 255 belum dilabeli (nodata). Tidak ada sampel keruh (1) yang sudah disahkan dalam sepuluh area ini. Nilai 255 tidak menyatakan air atau ketiadaan gulma. Kelompok lembar gambar bukan nilai kelas; M03/M04 tetap di lembar bernomor 1 dengan anotasi 99 agar tautan lama tetap berlaku.

Peninjau telah melihat label dan peta proyek pada percakapan sebelumnya; anotasi ini tidak diklaim buta terhadap riwayat tersebut. Digitasi awal memakai tampilan sumber tanpa overlay prediksi dan tanpa nilai NDVI/FAI. Peninjauan ulang 20 November menambahkan statistik band, perbandingan skala fisik dan rujukan resmi khusus identitas fasilitas. Tidak ada threshold yang menghasilkan label atau pelatihan model baru.

Label sementara 32 petak, label percontohan 16 petak, empat TIFF sumber, model, split dan skor validasi memiliki hash yang sama sebelum/sesudah. Jumlah area disetujui untuk pelatihan: 7. Catatan review dipisahkan dari konfirmasi kelas.

Keputusan review diperbarui pada berkas anotasi yang sama. Untuk penyusunan dataset gunakan fitur approved_for_training=true; mask juga memuat area usulan yang belum diterima. Penggabungan dataset dan pemisahan sampel dilakukan sebelum eksperimen berikutnya; skrip ini tidak melatih ulang model.

Reproduksi: `python -m scripts.anotasi_visual_manual`. Pengulangan memakai nama berkas yang sama dan mempertahankan keputusan review pengguna yang sudah tercatat.
