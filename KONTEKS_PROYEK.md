# Konteks Tugas Besar Pengolahan Citra Digital

## Tujuan dan cakupan terbaru

Target utama penelitian adalah mendeteksi dan memantau alga/gulma di waduk Indonesia sebagai dukungan peringatan dini gangguan air bersih dan kematian ikan. Strategi pemisahan menggunakan empat kelas keluaran, yaitu air relatif jernih, air keruh, alga/gulma dan keramba. Kelas air dan keramba membantu mengurangi salah deteksi alga/gulma. Akurasi terhadap glint, awan/bayangan dan gangguan yang terwakili data menjadi fokus pengujian.

Nama operasional air bersih adalah air relatif jernih secara optik. Empat kelas sudah ditetapkan pengguna. Definisi visual dan aturan piksel campuran diuji pada percontohan. Keramba valid masuk domain, sampel latih dan evaluasi. Label jernih belum menetapkan kelayakan konsumsi.

Pengguna memilih Saguling, Cirata dan Jatiluhur untuk pemeriksaan awal. Pengguna pernah memakai GEE. Sebelum mengoperasikan browser atau aplikasi pada laptop, minta izin karena laptop mungkin sedang dipakai. Izin pemeriksaan browser/GEE diberikan pada 5 November 2026 untuk sesi ini. Jangan menganggap izin sesi ini sebagai izin otomatis pada sesi lain. Pencarian rujukan dibatasi pada sumber publik yang dapat diperiksa tanpa menghubungi pihak luar.

FAKTA spesifikasi Sentinel-2 adalah band analisis memiliki resolusi asli 10 atau 20 m. Satu piksel analisis 10 m mewakili area nominal 10 x 10 m. Keterbedaan target harus dinilai pada ukuran objek dan label rujukan yang tersedia. Pemilihan Sentinel-2 sebagai sumber yang cukup untuk empat target adalah ASUMSI yang perlu diuji pada percontohan data. [Katalog resmi](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

Glint dan bayangan diuji untuk kondisi yang masih memiliki informasi serta rujukan kelas. Awan tebal menghasilkan area tidak teramati. Sumber tanggal lain, jika dipakai, harus disertai tanggal dan dibedakan dari pengamatan aktual. Rancangan belum menetapkan rekonstruksi kondisi saat ini di balik awan. [Batas sensor optik](https://www.emsa.europa.eu/faq/375-faq-cms-satellites/3629-what-kind-of-sensors-are-on-board-the-satellites-that-emsa-uses-for-cms.html)

## Kedudukan keramba dan batas bukti

Keramba adalah kelas pembeda untuk menguji dan mengurangi alarm palsu alga/gulma. Tujuan ilmiah utamanya tetap deteksi alga/gulma. Tetapkan aturan campuran untuk keramba yang ditutupi vegetasi sebelum evaluasi. Sampel yang identitasnya tetap ambigu dicatat beserta alasan dan cakupannya.

FAKTA dari Muammal dan Marsisno, PDF lokal 580-Article Text-5048-1-10-20251213 (2).pdf, halaman PDF 5 dan 9-10, adalah KJA menjadi kelas tersendiri dan profil spektralnya dilaporkan berada di antara air dan vegetasi pada data mereka. Penelitian itu menggunakan fitur radar dalam pemisahan kelas. Ini mendukung pengujian KJA, sementara hasil metode proyek belum tersedia.

FAKTA dari USGS menyatakan bahwa rendahnya oksigen terlarut dapat menyebabkan kematian ikan, termasuk pada kondisi algal bloom tertentu. Hubungan sebab dan keadaan setiap waduk harus dinilai dari bukti setempat. [Sumber](https://www.usgs.gov/water-science-school/science/water-qa-what-causes-fish-kills)

FAKTA dari NASA menyatakan bahwa cyanotoxin tidak terdeteksi langsung dari ruang angkasa dan pemeriksaan sampel dibutuhkan untuk menilai toksin. Warna jernih atau luas tutupan pada peta belum menetapkan keamanan air. [Sumber](https://science.nasa.gov/missions/landsat/satellites-on-toxic-algae-patrol/)

ASUMSI yang diuji adalah perubahan tutupan yang terdeteksi dapat membantu memprioritaskan pemeriksaan. Jika data kejadian dan kualitas air belum tersedia, indikator diberi status prototipe berbasis pengamatan tutupan, dengan batas bukti yang jelas.

## Pertanyaan penelitian

> Seberapa baik pipeline mendeteksi alga/gulma dengan mengurangi kekeliruan terhadap air relatif jernih, air keruh dan keramba, serta bagaimana pengolahan citra memengaruhi hasilnya pada berbagai kondisi gangguan?

ASUMSI manfaat GLCM dan keterterapan antarwaduk diuji melalui perbandingan terkontrol. Definisi empat kelas, kecukupan resolusi dan label harus lulus percontohan sebelum eksperimen. Ambang akurasi dan cakupan yang diharapkan belum disepakati. Precision, recall dan F1 alga/gulma serta positif palsu pada air keruh/keramba menjadi ukuran utama. Metrik empat kelas dan cakupan valid menjadi pelengkap agar pertukaran hasil terlihat.

## Asal pemilihan referensi dan fungsi dalam proyek

Paper dikumpulkan dari percakapan awal tentang gangguan glint, awan, kekeruhan, pemisahan alga/vegetasi, dan pengolahan citra klasik. Masing-masing mendukung komponen atau alasan eksperimen. Hasil paper komponen belum membuktikan efektivitas pipeline proyek. Fungsi paper dan batas bukti tercatat di bagian rujukan di bawah.

### Koreksi terverifikasi pada kutipan awal Claude

- FAKTA dari Paulino, Bagian 2.2 dan 2.5, adalah 570 citra Sentinel-3 pada 2020-2024 divalidasi pada 11 lokasi pesisir AERONET-OC. Sekitar 97% sampel memiliki glint pada suatu tingkat. Angka itu bukan tingkat kegagalan setelah koreksi dan belum menggambarkan seluruh waduk Indonesia. [Paper](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2025.1690337/full)
- FAKTA dari artikel penerbit Bloom or Bluff adalah tanggal publikasi 2 Juli 2026. Benchmark membandingkan VLM dengan RF/SVM/XGBoost pada data Lake Erie. Ini belum merupakan perbandingan GLCM/K-Means dengan semua metode deep learning. [Paper](https://www.mdpi.com/2072-4292/18/13/2147)
- FAKTA dari Vinebrooke dkk. 2025, DOI 10.1139/cjfas-2024-0374, adalah studi di Pigeon Lake, Alberta, Kanada dengan validasi lapangan. Paper ini mendukung pembahasan keterbatasan pengamatan, sementara generalisasi khusus tropis memerlukan bukti lain. PDF primer berhasil dibuka melalui repositori institusi. [PDF](https://ftp-public.abmi.ca/home/publications/documents/660_vinebrookeetal2025TowardsGroundTruthingOfSatelliteImageryTrackHarmfulAlgalBloomsCanadianPrairie.pdf)
- Klaim kebaruan global pipeline serta ketiadaan kajian lokasi tertentu masih PERLU VERIFIKASI sebelum dipakai dalam laporan.
- Halaman NASA tentang Applying Machine Learning to Harmful Algal Blooms dan teks primer artikel ScienceDirect S2589914725000684 belum berhasil diakses. Rincian kedua kutipan itu masih PERLU VERIFIKASI. Sumber NASA lain tentang batas pengamatan toksin sudah diperiksa dan dicantumkan pada bagian batas bukti.

## Dasar dari paper lokal

- [Pu dkk. (2022)](reference/Utama/remotesensing-14-01988%20%281%29.pdf) menggabungkan beberapa indeks. Badan paper terutama menunjukkan gangguan kekeruhan pada FAI. NDVI disebut kurang terganggu oleh sinyal air keruh, tetapi dapat melewatkan sinyal alga yang lemah atau berkepadatan rendah (Bagian 4.1). Metode lengkapnya juga memakai *Vegetation Presence Frequency* lintas waktu untuk membedakan alga dari vegetasi akuatik. Jika hanya tahap ekstraksi tutupan yang diterapkan, laporkan sebagai adaptasi metode Pu dkk. dan dokumentasikan perubahan aturan atau ambangnya.
- [Xin dkk. (2025)](reference/Utama/land-14-00592%20%282%29.pdf) memetakan alga dan beberapa tipe vegetasi akuatik di beberapa danau menggunakan Sentinel-1 dan Sentinel-2. Studi ini menunjukkan bahwa pemetaan beberapa tipe tutupan dan pengujian lintas danau sudah dilakukan.
- [Tavus dan Kocaman (2023)](reference/Tekstur%20GLCM%20untuk%20Klasifikasi%20Vegetasi%20Air%20%283%29/isprs-archives-XLVIII-M-1-2023-601-2023%20%281%29.pdf) melaporkan manfaat GLCM untuk pemetaan vegetasi tergenang pada kejadian banjir. Temuan tersebut mendasari hipotesis manfaat tekstur untuk tutupan terapung yang akan diuji dalam proyek.
- [Paulino dkk. (2025)](reference/Sun%20Glint%20%26%20Koreksi%20Iluminasi%20%282%29/frsen-6-1690337%20%281%29.pdf) menguji koreksi glint pada Sentinel-3 OLCI dengan pengamatan rujukan pesisir dan melaporkan kesulitan pada kondisi glint tinggi. Efektivitas homomorphic filtering berbasis FFT pada Sentinel-2 di waduk Indonesia masih merupakan hipotesis.
- [Muammal dan Marsisno (2025)](reference/Tekstur%20GLCM%20untuk%20Klasifikasi%20Vegetasi%20Air%20%283%29/580-Article%20Text-5048-1-10-20251213%20%282%29.pdf) sudah memetakan eceng gondok di Rawa Pening dengan Sentinel-1, Sentinel-2, Random Forest, dan CNN. Ketersediaan rujukan visual berbeda antarwaktu dan memengaruhi kekuatan verifikasi.

Gunakan judul atau nama penulis terverifikasi saat mengutip. FFT, transformasi warna dan GLCM merupakan kandidat pengolahan yang memerlukan alasan serta uji kontribusi. Kebutuhan mata kuliah PCD menjadi dasar pemilihan pipeline.

## Penyelarasan dengan Kurikulum Mata Kuliah PCD (POLBAN)

FAKTA terverifikasi dari arsip perkuliahan resmi mahasiswa (`C:\Users\Lenovo\OneDrive - Politeknik Negeri Bandung\Materi Farhan Fauzan\Semester 5\PCD` oleh Dr. Priyanto Hidayatullah) dan modul praktikum GEE (`[GEE2026_3B_D4_2024]_ModulGEE_059_060.docx`):
1. **Cakupan Pembelajaran:** Perkuliahan teori dan praktik di kelas telah mencapai **Topik 11 (Kontur)** dari total 14 Bab silabus.
2. **Kesesuaian Operasi PCD:** Operasi-operasi utama pada Tubes ini bersumber langsung dari materi perkuliahan yang sudah dipelajari:
   - **Bab 3 (Citra Digital):** Representasi matriks citra raster $M \times N \times C$, Float32, resolusi spasial 10 m, proyeksi UTM Zone 48S.
   - **Bab 4 (Operasi Dasar):** Operasi titik (kalibrasi radiometrik SR), operasi aljabar citra (NDVI, MNDWI, FAI), dan operasi logika Boolean.
   - **Bab 5 & 8 (Histogram & Perbaikan Kualitas):** Peregangan kontras (*contrast stretching*) persentil 1%–99% untuk komposit RGB, False Color NIR, dan SWIR.
   - **Bab 6 (Konvolusi & Filter Spasial):** Penggunaan kernel / jendela spasial lokal $5 \times 5$.
   - **Bab 9 (Citra Biner & Morfologi):** Thresholding biner untuk *Water Masking* ($\text{MNDWI} > 0$) dan operasi morfologi dilasi buffer 2 piksel pada masker awan/bayangan.
   - **Bab 10 & 11 (Deteksi Tepi & Kontur):** Pelacakan batas garis pantai waduk (*boundary following*) dan ekstraksi kontur klaster hamparan gulma.
   - **Bab 13 (Tekstur GLCM - Eksplorasi Tingkat Lanjut):** Penerapan fitur tekstur Haralick orde kedua ($5 \times 5$, 16 level keabuan) sebagai materi lanjutan untuk menekan alarm palsu keramba KJA terhadap gulma.
3. **Klarifikasi Indeks Air vs Alga:** Berdasarkan tugas praktikum GEE mahasiswa, NDWI (McFeeters) dan MNDWI (Xu) berfungsi untuk **Water Masking** (memotong batas daratan). Sedangkan untuk **mendeteksi vegetasi mengapung di atas substrat air** digunakan aljabar **NDVI** dan **FAI** bersama band reflektansi SR Sentinel-2.

## Kelayakan topik dan posisi terhadap penelitian terdahulu

Penelusuran 5 November 2026 mengonfirmasi bahwa gangguan kekeruhan, awan, glint dan kemiripan objek sudah diteliti. Layak sebagai tugas besar melalui evaluasi terukur pada data terpilih. Klaim bahwa masalah ini belum pernah diteliti atau metode proyek baru secara global belum terbukti.

- Harmel dkk. 2018 mengembangkan GRS berbasis SWIR untuk sunglint Sentinel-2-like pada perairan darat dan laut. [Paper primer](https://insu.hal.science/insu-01628728/preview/Harmel_etal_2018_sunglint_sans%20marque.pdf). Akses ulang PDF tertahan halaman akses HAL. Fungsi GRS dikonfirmasi juga pada [dokumentasi pengembang](https://grs.readthedocs.io/en/latest/). Detail metode yang belum terbaca tidak dianggap terverifikasi
- Lima dan Martins 2026, preprint arXiv, melaporkan evaluasi pemetaan bloom pesisir Landsat-Sentinel-2 dalam kondisi awan/glint. Abstrak primer sudah diperiksa. Gunakan sebagai contoh arah riset terkini, dengan status preprint dan konteks pesisir disebutkan. [Preprint](https://arxiv.org/abs/2606.17242)

Fokus ilmiah yang diusulkan adalah mengukur alarm palsu dan tutupan yang terlewat pada air keruh dan keramba, serta pengaruh kualitas citra terhadap cakupan pengamatan dan peringatan. Pemilihan skenario utama harus mengikuti bukti serta rujukan yang tersedia. ASUMSI bahwa GLCM membantu tetap diuji. Hindari menjanjikan penyelesaian semua jenis gangguan sekaligus.

FAKTA dari EMSA menyatakan ketergantungan sensor optik pada cuaca dan cahaya serta keterbatasannya pada tutupan awan. [Dokumentasi resmi](https://www.emsa.europa.eu/faq/375-faq-cms-satellites/3629-what-kind-of-sensors-are-on-board-the-satellites-that-emsa-uses-for-cms.html)
Keputusan rancangan adalah menandai area awan tebal sebagai tidak teramati dan melaporkan cakupan valid, tanggal pengamatan terakhir serta selang antarpengamatan. Filter iluminasi bukan bukti pemulihan pengamatan aktual di balik awan. Sun glint memerlukan flag dan pengujian koreksi tersendiri. SCL tidak menyediakan kelas glint. Data pra-mask disimpan untuk mode ketat dan mode diagnostik, agar bayangan/cirrus yang masih dapat dirujuk tidak hilang dari analisis kondisi.

## Status rancangan

Dokumen diselaraskan pada 5 November 2026. Protokol tahap 1 versi 2.7 memuat rancangan empat kelas dan uji gangguan. Definisi operasional diperiksa pada percontohan, dengan kelayakan keramba pada grid kandidat diperiksa lebih awal. Spesifikasi tahap 2 versi 1.8 masih parsial karena kelayakan sensor, pilihan koreksi glint dan parameter eksperimen belum dituntaskan.

Spesifikasi tahap 2 menyimpan hasil verifikasi skala dan indeks serta calon pengolahan. B adalah baseline empat kelas dengan calon fitur spektral. C menambah GLCM pada B. Regresi logistik L2 adalah kandidat awal yang sama untuk keduanya, dengan parameter dari pengembangan. A adalah pembanding biner tambahan yang menunggu definisi indeks ketiga. A tidak menjadi syarat untuk menjalankan eksperimen B/C yang lengkap. Contoh citra tersedia untuk pemeriksaan; dataset eksperimen berlabel, model dan hasil evaluasi belum tersedia.

FAKTA pemeriksaan data: katalog Earth Search 2023–2026 ditelusuri untuk tile 48MYT melalui kotak pencarian kecil di Saguling; 2026 dibatasi sampai 5 November. Ditemukan 310 entri produk, termasuk versi pemrosesan berbeda, bukan 310 pengamatan waduk yang sudah diterima. Sebanyak 24 potongan RGB 10 m sudah diunduh dan diperiksa untuk tiga waduk. Metadata awan tile hanya untuk pencarian awal dan bukan persentase awan lokal waduk. Bukti berupa katalog STAC, GeoTIFF, PNG dan [manifest pemeriksaan](tmp/pemeriksaan_citra/inspection_manifest.json). Kotak unduh masih mencakup daratan. TCI hanya tampilan, bukan reflektansi masukan model. Label final masih nol.

Pola berulang yang menjadi kandidat kelompok keramba terlihat di ketiga waduk. Cirata dan Jatiluhur juga memperlihatkan area hijau yang berdekatan dengan pola tersebut. Ini FAKTA tentang tampilan citra, sedangkan identitas objek dan keterbedaan empat kelas masih harus dibuktikan melalui rujukan serta percontohan dua orang. Air gelap tidak otomatis jernih; warna hijau tidak otomatis alga atau eceng gondok. Belum tersedia sampel glint terverifikasi atau label lengkap keempat kelas. Objek lain, termasuk kandidat panel surya terapung di Cirata, perlu diperiksa ketika menetapkan domain dan tidak dipaksa menjadi keramba/alga.

Pemeriksaan rujukan primer menemukan: [Chuzaimah dkk. 2025, Saguling](https://jurnal.unpad.ac.id/akuatika-indonesia/article/view/57350) melaporkan Sentinel-2 2019–2023 dengan pembanding PlanetScope; [Rahman dkk. 2024, Jatiluhur](https://ejournal.kesling-poltekkesbjm.com/index.php/JKL/article/view/885) membahas vegetasi air memakai Sentinel-2A; [ESA GDA 2025](https://gda.esa.int/story/understanding-the-planning-challenges-for-floating-solar-pv-in-indonesia/) membahas pemetaan keramba di ketiga waduk dengan EO dan Google Earth Pro. Sumber-sumber ini mengonfirmasi adanya studi relevan, tetapi belum menyediakan label piksel bertanggal yang sudah diterima proyek. Gambar 6 ESA sudah dilihat dan memperlihatkan keramba serta tutupan hijau; gambar publikasi tersebut bukan poligon rujukan siap pakai. Tanggal Sentinel-2 2024/09/01 pada keterangannya belum cocok dengan hasil pencarian Earth Search untuk lokasi ini; jangan menetapkannya sebagai ID citra proyek sebelum direkonsiliasi.

REKOMENDASI RANCANGAN hasil perbandingan 2023–2026: **2025 menjadi tahun utama untuk seleksi pasangan citra–rujukan**. Alasannya adalah pilihan rujukan resolusi tinggi 2025 sudah ditemukan pada lokasi contoh ketiga waduk, dengan kandidat Sentinel-2 dekat tanggalnya yang sudah diperiksa. Ini penilaian kelayakan awal, bukan FAKTA bahwa 2025 paling akurat atau seluruh dataset telah layak. Pengguna menyerahkan pemilihan tahun berdasarkan kecocokan penelitian; tidak mewajibkan 2026. Tahun final dan tanggal diterima dikunci setelah pemeriksaan label. 2024 menjadi cadangan penting; 2026 dapat menjadi contoh penerapan tambahan jika rujukannya layak. Jangan menambah eksperimen lintas tahun sebagai kewajiban baru.

| Waduk | Pilihan historis Google Earth di lokasi contoh | Kandidat Sentinel-2 yang diperiksa | Batas temuan |
|---|---|---|---|
| Cirata | 14 Mei 2025; pilihan sebelumnya 19 Maret 2024 | 5, 8, 13, 18 Mei 2025; 19 Maret dan 21 Agustus 2024 | 13 Mei hampir seluruhnya berawan; 18 Mei banyak awan; 5/8 Mei menyisakan lebih banyak permukaan teramati. Selisih terhadap rujukan belum dinyatakan layak untuk tutupan yang bergerak. |
| Saguling | 25 Juli 2025; pilihan lebih lama yang ditemukan 29 September 2023; terbaru 26 Juni 2026 | 24 Juli 2025; 27 Juni dan 9 Juli 2026 | 24 Juli memperlihatkan permukaan air dan pola kelompok keramba; 27 Juni banyak tertutup awan. Kecocokan sampel belum tervalidasi. |
| Jatiluhur | 5 September 2025; terbaru 19 Juli 2026 | 5 September 2025; 9 dan 17 Juli 2026 | 5 September memperlihatkan air/pola keramba dengan awan di sebagian area. Tanggal kalender yang sama belum membuktikan tanggal tiap piksel rujukan sama. |

FAKTA batas tanggal: status bar masih menunjukkan rentang “lebih lama–tanggal”, dan Google menjelaskan tanggal slider berarti citra diambil pada atau sebelum tanggal tersebut. Mosaik dapat memiliki beberapa tanggal. Periksa tanggal/penyedia, keselarasan dan kestabilan objek pada setiap sampel sebelum diterima. Koordinat dan catatan ada di [catatan rujukan](tmp/pemeriksaan_citra/reference_observations.json); [dokumentasi Google Earth](https://support.google.com/earth/answer/6327779?hl=en). Penelusuran contoh belum mencakup seluruh area/tanggal. Ketiadaan pilihan 2024 atau 2026 di satu contoh bukan bukti ketiadaan rujukan di seluruh waduk.

FAKTA sumber tambahan: laporan teknis ETP, [PDF lokal](tmp/pemeriksaan_citra/ETP_Phase4_Floating_PV_2025.pdf), halaman PDF 45/cetak 43, Gambar 17, menampilkan Cirata dengan citra Sentinel-2 5 Mei 2025 dan menyebut eceng gondok. Gambar dan tanggal tertanamnya sudah diperiksa. Bagian teks membahas maksimum tutupan 2022–2024; jangan menafsirkannya sebagai dataset label lengkap 2025. Gambar berbasis Sentinel-2 tersebut memberi konteks, bukan rujukan resolusi tinggi independen untuk menguji citra yang sama. [Sumber ETP](https://www.energytransitionpartnership.org/wp-content/uploads/2025/10/Phase-4-The-Floating-PV-Sites.pdf).

Contoh 19 Maret 2024 di ketiga waduk memperlihatkan pola cerah luas di air; ini calon kondisi gangguan, bukan glint terverifikasi. Rekomendasi periode dan batasnya ada di [penilaian tahun](tmp/pemeriksaan_citra/year_selection_assessment.json). Akses GEE belum berhasil menghasilkan editor pada sesi pemeriksaan; sumber publik dan Google Earth dapat digunakan. Jangan menganggap tahap 3 atau kelayakan empat kelas sudah selesai.

## Aturan verifikasi untuk pekerjaan selanjutnya

- **FAKTA** — Pernyataan yang sudah diperiksa terhadap sumber primer, data proyek, atau hasil eksperimen yang dapat ditelusuri. Cantumkan sumber dan batas berlakunya. Bedakan hasil yang dilaporkan paper dari hasil yang diperoleh kelompok.
- **ASUMSI** — Dugaan, hipotesis, atau premis sementara yang dipakai untuk merancang pekerjaan. Sebutkan bagaimana asumsi itu akan diuji.
- **PERLU VERIFIKASI** — Informasi yang buktinya belum diperiksa atau belum cukup. Sebutkan apa yang perlu dicek. Hindari memakai informasi ini sebagai dasar kesimpulan.
- Periksa ulang referensi dan informasi dari pengguna maupun asisten sebelum digunakan sebagai bukti. Untuk paper, cocokkan identitas dan periksa bagian metode, hasil, serta batasan yang mendukung klaim. Untuk dataset, cek sumber asli, cakupan, tanggal, band, dan asal label. Untuk hasil research, buka sumber asli dan cocokkan setiap klaim penting dengan isinya. Catat ketidakpastian jika sumber belum bisa diperiksa.
- Status saat ini. **FAKTA** — lokasi dipilih pengguna, contoh 2023–2026 sudah diperiksa, dan pilihan historis 2025 ditemukan di tiga lokasi contoh. **REKOMENDASI RANCANGAN** — tahun utama seleksi 2025. **ASUMSI** — GLCM dapat mengurangi kekeliruan. **PERLU VERIFIKASI** — pasangan citra–rujukan per sampel, identitas tutupan, keberadaan glint, dan performa model.

## Ketentuan penjelasan

Berikan penjelasan terperinci saat diminta menjelaskan atau saat menjelaskan keputusan proyek. Definisikan istilah saat pertama dipakai. Uraikan apa yang dikerjakan, mengapa diperlukan, bagaimana melakukannya, dan cara memeriksa hasilnya. Sertakan contoh bila membantu. Tandai contoh hipotetis sebagai ilustrasi dan terapkan label FAKTA, ASUMSI, atau PERLU VERIFIKASI pada klaim sesuai bukti.

Protokol operasional tahap 1 tersedia di [PROTOKOL_TAHAP_1.md](PROTOKOL_TAHAP_1.md).

## Verifikasi aktif dan urutan kerja hasil review

Lakukan verifikasi aktif sebelum menjawab. Telusuri paper asli, lampiran, dokumentasi resmi, atau data proyek. Berikan FAKTA beserta sumber dan batasnya. Jika sumber tidak menetapkan suatu rincian, nyatakan fakta tentang keterbatasan sumber dan pisahkan keputusan implementasi atau ASUMSI yang akan diuji. Jangan mengganti bukti yang hilang dengan tebakan. Protokol versi 2.7 dan spesifikasi tahap 2 versi 1.8 menyimpan keputusan rancangan terkini. Verifikasi yang belum selesai diberi batas, pemilik tahap dan dampaknya terhadap pekerjaan.

### Temuan untuk konfigurasi A

A-Gambar dan A-Teks merupakan rencana pembanding biner tambahan berdasarkan tahap ekstraksi Pu. Variasi ambang NDVI adalah > 0 dan > -0,1. Ambang FAI > 0,003 dan indeks bernotasi NDWI_R-SWIR > 0 tercantum di sumber. Rumus, tanda dan band indeks ketiga masih PERLU VERIFIKASI. Rincian sumber serta batasnya ada di SPESIFIKASI_TAHAP_2.md. A belum siap dievaluasi dan belum menyediakan keluaran empat kelas.

### Tahapan yang berlaku

Urutan umum dipertahankan. Rincian mengikuti kebutuhan empat kelas dan uji gangguan.

1. Tetapkan protokol deteksi alga/gulma dengan empat kelas pembeda. Jelaskan definisi visual, gangguan yang diuji, area tidak teramati, metrik per kelas serta kriteria keberhasilan. Nama kelas sudah disepakati. Aturan visual dan piksel campuran diperiksa saat percontohan.
2. Tinjau metode dan spesifikasi data untuk empat kelas. Pilih calon pengolahan kualitas/glint serta fitur spektral, warna, tekstur atau bentuk yang beralasan. B menjadi baseline empat kelas dan C menguji GLCM pada pengolahan awal yang sama. A bersifat tambahan biner. Setiap pilihan sementara dikunci pada pengembangan sebelum uji.
3. Seleksi citra dan rujukan beberapa waduk, kelas dan kondisi gangguan. Tahap ini dapat berjalan paralel dengan tahap 2. Uji kelayakan resolusi serta label, termasuk keramba. Catat kandidat diterima/ditolak dan kecocokan tanggal. Kembalikan pilihan sensor atau kelas ke pembahasan jika data belum mendukung.
4. Siapkan dataset pada grid konsisten dengan data pra-mask, mask ketat, mode diagnostik berflag, band, metadata dan label. Pertahankan keramba valid. Buat versi pengolahan awal yang akan dibandingkan sambil mempertahankan sumber dan jejak pengolahannya.
5. Lakukan percontohan label dua orang dan perbaiki aturan sebelum label penuh. Kunci sampel latih, validasi spasial dan waduk uji. Tetapkan kecukupan blok, parameter, kriteria hasil serta aturan area campuran tanpa melihat skor uji.
6. Implementasikan baseline dan pipeline kandidat. Pisahkan uji kontribusi tekstur dari uji koreksi glint melalui perbandingan terkontrol. Pilih parameter di pengembangan, lalu kunci sebelum evaluasi waduk uji.
7. Evaluasi empat kelas per waduk dan per kondisi gangguan. Laporkan confusion matrix, precision/recall/F1 per kelas, cakupan valid, kasus air keruh/keramba tertukar dengan alga/gulma, serta ketidakpastian yang dapat diestimasi.
8. Buat peta dan analisis perubahan antarwaktu yang sebanding. Uji indikator peringatan jika rujukan dampak tersedia. Susun laporan, demo, kode dan metadata yang dapat diulang beserta batas pengamatan dan kinerjanya.

## Log progres bersama

Gunakan [PROGRES_PROYEK.md](PROGRES_PROYEK.md) sebagai ringkasan status terkini untuk kedua anggota dan AI masing-masing. Saat membuka chat baru atau bertukar hasil, mulai dari versi terbaru log ini, lalu buka konteks, protokol, dan sumber sesuai kebutuhan.

- Setelah setiap pertanyaan dan jawaban terkait proyek, perbarui log pada giliran yang sama. Ringkas topik dan hasil yang masih relevan, termasuk klarifikasi, keputusan, fakta yang diverifikasi, hasil review AI lain, dan pekerjaan terbuka. Gabungkan pembahasan berulang ke entri yang sama. Hindari menyalin percakapan.
- Jika verifikasi atau arahan terbaru pengguna membatalkan isi lama, hapus atau ganti entri tersebut langsung. Sunting bagian yang sudah ada pada file terkait dan konsolidasikan pengulangan. Buat bagian atau file baru hanya bila diminta atau diperlukan untuk deliverable baru yang jelas. Arahan terbaru pengguna menentukan cakupan dan prioritas. Fakta tetap mengikuti bukti.
- Bedakan pekerjaan yang selesai, draf, pilihan rancangan, dan hasil eksperimen. Verifikasi klaim dari kedua AI terhadap sumber sebelum mengangkatnya menjadi FAKTA. Cantumkan sumber atau lokasi bukti pada konteks proyek jika rincian itu diperlukan untuk pemeriksaan ulang.
- Jaga log tetap ringkas. Simpan penjelasan panjang di konteks, protokol, atau dokumen tahap yang relevan. Saat bertukar hasil, bagikan file terbaru melalui folder bersama atau lampirkan pada chat AI masing-masing.

## Alasan di balik pilihan proyek

Setiap kali menjelaskan atau mengusulkan pilihan proyek, sebutkan apa yang dipilih, mengapa pilihan itu sesuai dengan tujuan dan kondisi proyek, dasar buktinya, serta dampaknya terhadap data, eksperimen, atau kesimpulan. Ini berlaku untuk lokasi, tanggal, dataset, label, metode, fitur, parameter, metrik, dan keputusan lain. Untuk alternatif yang memang sedang dipertimbangkan, jelaskan perbedaan yang memengaruhi pilihan. Bedakan FAKTA dari ASUMSI dan keputusan rancangan. Jelaskan cara memeriksa pilihan sementara pada data pengembangan.
