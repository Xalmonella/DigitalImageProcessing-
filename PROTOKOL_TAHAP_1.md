# Protokol Tahap 1 - Segmentasi Permukaan Waduk Indonesia

Versi 3.0, diperbarui 19 November 2026. Pengguna mengizinkan ML dan revisi. Empat target serta kebijakan piksel campuran tetap berlaku. Konfigurasi dan pembagian ditulis sebelum skor; hasil label sementara merupakan pengembangan, bukan evaluasi final. Domain dan rujukan masih memerlukan verifikasi.

Implementasi membandingkan LR L2 dan RF pada sampel serta empat bagian spasial lama yang sama. Sel 1 km dan petak <=100 m tetap digabung. Kuantisasi, scaler LR dan envelope review dipelajari dari latih tiap bagian. Pemilihan keluarga model memakai bagian dalam dengan F1 gulma, positif palsu dan kesederhanaan sebagai urutan kriteria. Jika satu bagian latih dalam kehilangan kelas, gunakan LR cadangan tetap dan nyatakan pemilihan tidak lengkap. Kelas keruh hanya dua kelompok spasial; jumlah piksel tidak dianggap jumlah kondisi independen.

Aturan NDVI/FAI dipelajari dari grid yang ditetapkan di data latih bagian luar, dengan recall latih minimal 0,95; validasi aturan memakai bagian luar. Nilai akhir dipelajari dari seluruh pengembangan, kemudian dikunci sebelum pengamatan lain. Review skor/envelope/ketidaksepakatan B/C dilaporkan bersama cakupan dan recall terhadap seluruh rujukan sementara, termasuk abstensi. Cakupan yang menurun tidak disembunyikan oleh metrik pada bagian diterima. Cirata 2026 sudah kasus diagnosis yang diketahui. Tidak ada penyetelan dari skor/label Saguling atau Jatiluhur. Usulan model bukan rujukan uji. Keramba ditampilkan ungu tanpa bounding box.

## 1. Tujuan, dasar bukti, dan batas pekerjaan

Tujuan utama penelitian adalah mendeteksi alga/gulma secara andal sebagai dukungan pemantauan waduk dan peringatan dini. Air relatif jernih, air keruh dan keramba menjadi kelas pembeda agar objek tersebut tidak keliru ditandai sebagai alga/gulma. Peta empat kelas adalah strategi keluaran. Pengaruh gangguan, keterbedaan label dan kecukupan sensor diuji sebelum model dikunci.

**FAKTA dari sumber.** Pu dkk. melaporkan gangguan kekeruhan terhadap FAI dan menggabungkan NDVI, FAI, dan indeks bernotasi NDWI_R-SWIR untuk mengekstraksi sinyal alga serta vegetasi akuatik. Tahap berikutnya memakai VPF untuk membedakan keduanya. Target paper mencakup vegetasi terendam. Tahap ekstraksinya akan diadaptasi untuk target tutupan terapung proyek, dengan perbedaan target dijelaskan pada laporan. Dasar klaim ada di Bagian 3.1.1, 4.1, dan 4.4, halaman 4-5 dan 9-14 PDF. [Sumber Pu dkk.](reference/Utama/remotesensing-14-01988%20%281%29.pdf)

**ASUMSI yang diuji.** Tekstur lokal dapat membantu membedakan air tampak keruh dan hamparan terapung. Kondisi antarlokasi dapat memengaruhi keterterapan konfigurasi yang sama. Keduanya diuji dengan sampel independen dan model terkunci pada waduk uji. Perbedaan skor antarwaduk hanya mendeskripsikan hasil di lokasi tersebut. Penyebab fisiknya membutuhkan bukti tambahan.

**KEPUTUSAN RANCANGAN.** Tetapkan kelas berdasarkan permintaan pengguna dan bukti rujukan. Uji definisi operasional empat kelas agar label bisa diidentifikasi secara konsisten. Klaim kualitas air minum, toksisitas, kadar sedimen, dan prediksi kematian ikan membutuhkan pengukuran tambahan di luar evaluasi peta ini. Manfaat peringatan dini menjadi konteks pemanfaatan.

Segmentasi empat kelas mendukung pemantauan perubahan dan prioritas pemeriksaan waduk. Perubahan luas dihitung pada cakupan valid yang sebanding, dengan tanggal dan selang pengamatan. Validasi peringatan dampak membutuhkan rujukan kejadian atau kualitas air bertanggal. Jika rujukan tersebut belum tersedia, hasil berstatus prototipe indikator berbasis pengamatan.

Awan tebal diberi status tidak teramati. Pengolahan glint atau bayangan diuji pada area yang masih memiliki informasi dan rujukan kelas. Gangguan yang tidak terwakili pada data tidak masuk klaim hasil. Dasar hubungan oksigen dan ikan tersedia pada [USGS](https://www.usgs.gov/water-science-school/science/water-qa-what-causes-fish-kills), sedangkan batas pengamatan cyanotoxin dijelaskan oleh [NASA](https://science.nasa.gov/missions/landsat/satellites-on-toxic-algae-patrol/).

## 2. Pertanyaan dan hasil yang dicari

1. Apakah setiap kelas yang diminta dapat diberi label konsisten pada resolusi dan rujukan terpilih?
2. Bagaimana kinerja per kelas berubah pada kondisi glint, bayangan/awan tipis yang masih dapat dirujuk, dan kondisi lebih baik?
3. Apakah penambahan tekstur atau tahap koreksi memperbaiki hasil pada sampel uji yang sama?
4. Berapa cakupan area yang tetap dapat diamati? Bagaimana batas ini memengaruhi pemantauan perubahan?

## 3. Definisi kelas awal dan aturan kelayakan

| Kelas keluaran | Definisi operasional awal | Pekerjaan sebelum label dikunci |
|---|---|---|
| Air bersih | Air relatif jernih secara optik | Tetapkan contoh jernih dan bukti visual, tanpa menyimpulkan aman diminum |
| Air keruh | Air terbuka yang tampak keruh | Pisahkan dari kilau, bayangan dan pengaruh dasar yang ambigu |
| Alga/gulma | Hamparan atau tutupan target yang didukung rujukan, termasuk eceng gondok bila identitasnya terkonfirmasi | Tetapkan contoh tutupan dan aturan campuran dengan air atau keramba |
| Keramba | Struktur keramba yang dapat dikenali dari rujukan | Sertakan contoh keramba dan aturan jika bercampur vegetasi |

Kode label final ditetapkan setelah definisi dan percontohan. Area tidak teramati atau tidak dapat dilabeli dicatat terpisah. Kategori tersebut tidak dipaksa menjadi salah satu objek. Mask kualitas dan ketidakpastian label disimpan terpisah. Keramba valid tetap masuk domain, latih dan evaluasi.

Klaim bisa membedakan empat kelas belum terbukti. Jika dua label tidak dapat dibedakan dengan rujukan dan sensor, laporkan temuan itu dan revisi definisi atau sumber data bersama pengguna sebelum eksperimen penuh.

## 4. Konfigurasi yang dibandingkan

| ID | Masukan dan cara memperoleh aturan | Keluaran | Peran |
|---|---|---|---|
| A-Gambar | Adaptasi tiga indeks Pu. indeks bernotasi NDWI_R-SWIR > 0 OR NDVI > 0 OR FAI > 0,003 | Air atau sinyal positif | Pembanding tambahan biner berdasarkan Gambar 3 |
| A-Teks | Sama dengan A-Gambar, hanya ambang NDVI menjadi > -0,1 | Air atau sinyal positif | Uji sensitivitas terhadap ketidakkonsistenan paper |
| B | Fitur spektral yang ditetapkan dari tahap spesifikasi, dilatih pada label pengembangan | Kelas final yang tervalidasi | Dasar untuk uji penambahan tekstur |
| C | Seluruh fitur B ditambah GLCM, dilatih pada data yang sama | Kelas final yang tervalidasi | Mengukur kontribusi tekstur |

Rumus, band, konvensi tanda, grid, dan aturan piksel tidak valid A diselesaikan sebelum eksperimen A. Ketidaklengkapan A tidak menghalangi percontohan atau eksperimen empat kelas B/C dengan spesifikasi mandiri yang lengkap. Catat sebagai adaptasi jika spesifikasi paper tidak cukup untuk reproduksi persis. A-Gambar dan A-Teks menggunakan pengolahan yang sama. Alasan menjalankan keduanya adalah mendokumentasikan dampak dua ambang yang tertulis. Jika eksperimen A dilakukan, pilihan varian utama dalam perbandingan biner tidak diganti berdasarkan skor uji.

B menjadi baseline empat kelas, sedangkan C menambah GLCM pada fitur dasar yang sama. Keduanya menggunakan label yang lulus percontohan. A tetap pembanding biner sinyal vegetasi versus air. Kelompok label yang dapat digabung untuk menilai A ditetapkan setelah definisi objek jelas, dengan objek di luar target asal paper dicatat. A belum menyediakan klasifikasi empat objek.

Jika A dilaksanakan, A-Gambar dan A-Teks memakai ambang dari paper yang dikembangkan penulis pada data mereka. B/C memakai label proyek untuk pelatihan. Karena sumber aturan dan target asalnya berbeda, selisih A vs. B/C menggambarkan kinerja pendekatan keseluruhan. Perbandingan B vs. C adalah dasar kesimpulan kontribusi tekstur pada model yang dipilih.

A-Kalibrasi bersifat opsional dan memerlukan label pengembangan. Pengujian kualitas citra dan penanganan glint masuk rancangan utama untuk kondisi yang datanya memadai. Metode FFT, HSV/Lab, K-Means, Random Forest atau fitur bentuk dipilih hanya jika sesuai kebutuhan dan sumbernya. Model serta metode pengolahan akhir dikunci setelah pengembangan, sebelum uji.

Tetapkan sampel kondisi lebih baik dan kondisi terganggu sebelum membaca hasil metode. Catat jenis gangguan serta dasar penentuannya. Susun perbandingan dengan dan tanpa koreksi glint pada sampel yang sama jika tersedia data berlabel yang mendukung. Metode koreksi ditetapkan dari sumber primer dan data pengembangan. Jika suatu gangguan tidak terwakili, batasi kesimpulan pada kondisi yang diuji.

Untuk mengukur kontribusi tekstur, B dan C memakai pengolahan awal yang sama. Untuk mengukur kontribusi koreksi glint, tahan pilihan fitur, pengklasifikasi serta prosedur pelatihan tetap sebanding dan laporkan perubahan cakupan. Jika model dilatih ulang pada versi terkoreksi, lakukan untuk kedua konfigurasi melalui pembagian dan prosedur yang sama. Koreksi tidak hanya diterapkan pada uji sementara latih tetap versi berbeda tanpa menamai eksperimen tersebut.

Gunakan mode mask ketat untuk hasil utama dan mode diagnostik berflag untuk kondisi bayangan/cirrus yang masih dapat diberi label rujukan. Data pra-mask disimpan. Detail angka SCL dan flag mengikuti spesifikasi tahap 2. Kedua hasil dilaporkan terpisah. Mode diagnostik memakai model terkunci dan tidak dipakai menyetel model dari hasil uji. Mode ini belum membuktikan kemampuan mengamati permukaan di balik awan tebal. Laporkan irisan sampel valid, cakupan dan semua alasan pengecualian. Glint memerlukan penandaan tersendiri, dengan status visual dugaan jika bukti pengukuran belum tersedia.

## 5. Pengklasifikasi B/C dan alasan pilihan

**KEPUTUSAN RANCANGAN SEMENTARA.** Regresi logistik multikelas dengan regularisasi L2 menjadi kandidat awal pengklasifikasi yang sama untuk B/C. Model ini belajar menghubungkan fitur dengan label dan menghasilkan probabilitas kelas. Regularisasi membatasi besarnya koefisien. Pilihan ini memberi dasar yang sederhana untuk menjelaskan pengaruh penambahan fitur. Dokumentasi resmi menjelaskan klasifikasi multikelas dan regularisasi. [Dokumentasi model](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)

Gunakan standardisasi fitur. Pelajari rata-rata dan simpangan baku hanya dari data latih, lalu gunakan parameter itu pada validasi dan uji. Aturan ini mencegah informasi uji masuk ke tahap pemrosesan yang dipelajari. [Dokumentasi kebocoran data](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

Tetapkan daftar kandidat fitur dan parameter di data pengembangan sebelum membaca skor uji. Untuk B/C, gunakan sampel latih, bobot sampel, pemisahan validasi, algoritma, dan prosedur penyetelan yang sama. Model boleh memilih kekuatan regularisasi berbeda melalui prosedur yang sama. Pilih model berdasarkan F1 alga/gulma pada validasi dengan melaporkan precision, recall serta positif palsu pada air keruh dan keramba. Tetapkan kebutuhan minimum recall dan cakupan pada pengembangan sebelum pencarian parameter. Jika F1 seri, gunakan rata-rata proporsi positif palsu pada air keruh dan keramba yang lebih rendah, lalu konfigurasi lebih sederhana. Macro-F1 empat kelas merupakan metrik pelengkap. Hitung metrik hanya jika penyebutnya mendukung. Aturan ini menyelaraskan pemilihan model dengan tujuan deteksi alga/gulma.

Prediksi B/C menggunakan kelas berprobabilitas terbesar. Standardisasi fitur spektral yang sama memakai sampel latih yang sama. Parameter kuantisasi yang diturunkan dari data juga dipelajari hanya dari latih. Saat cross-validation, ulangi langkah yang dipelajari di setiap bagian latih. Setelah pilihan dikunci, boleh latih ulang pada seluruh data pengembangan sebelum sekali mengukur hasil akhir waduk uji.

Kesimpulan kontribusi tekstur dibatasi pada model dan pengaturan yang diuji. Jika C tidak membantu, hasil tersebut belum menetapkan bahwa semua cara memakai tekstur akan gagal.

## 6. Seleksi lokasi dan kelayakan rujukan

Pengguna memilih Saguling, Cirata dan Jatiluhur. Target rancangan satu waduk pengembangan dan dua waduk uji; pembagian peran lokasi belum dikunci. Pilih berdasarkan ketersediaan data dan label sebelum melihat skor metode. Setelah membandingkan katalog dan contoh 2023–2026, rekomendasi kerja adalah **2025 sebagai tahun utama seleksi pasangan citra–rujukan**. Pilihan historis Google Earth 2025 ditemukan di lokasi contoh ketiganya. Ini rekomendasi kelayakan awal; tahun dan tanggal dataset final belum dikunci. Tahun 2024 tetap cadangan; penambahan 2026 mengikuti kebutuhan dan kelayakan label, bukan kewajiban eksperimen baru.

Calon pasangan yang sudah diperiksa adalah Cirata: pilihan Google Earth 14 Mei 2025 dan Sentinel-2 5/8/18 Mei; Saguling: pilihan 25 Juli 2025 dan Sentinel-2 24 Juli; Jatiluhur: pilihan 5 September 2025 dan Sentinel-2 pada tanggal kalender yang sama. Cirata 13 Mei hampir seluruhnya berawan dan tidak menjadi prioritas label permukaan. Rentang tanggal rujukan masih “lebih lama–tanggal”; selisih terhadap slider belum merupakan selisih akuisisi terverifikasi. Setiap pasangan masih memerlukan pemeriksaan independensi sumber, tanggal per sampel, keselarasan spasial, kestabilan tutupan, kelas dan kualitas. Belum ada label final. [Catatan rujukan](dataset/label_sampel/catatan_sumber_dan_review.json), [penilaian tahun](arsip/eksplorasi_citra/year_selection_assessment.json), dan [manifest 24 contoh](arsip/eksplorasi_citra/inspection_manifest.json).

Satu tahun utama tidak mewajibkan satu tanggal identik untuk seluruh waduk. Jika tanggal/musim berbeda, catat sebagai kondisi pengamatan; perbedaan kinerja antarwaduk tidak otomatis merupakan efek lokasi saja. Pengamatan perubahan tutupan tetap memerlukan beberapa tanggal yang sebanding dalam waduk yang sama. Keberadaan citra dari beberapa tahun belum membuktikan kemampuan pemantauan temporal.

Log seleksi mencatat waduk, rentang waktu pencarian, ID citra yang diperiksa, tanggal, kondisi awan lokal, calon kelas, sumber rujukan, tanggal rujukan, serta keputusan diterima atau ditolak dan alasannya. Simpan kandidat yang pernah diperiksa. Ini memungkinkan pembaca menilai batas seleksi.

Utamakan rujukan tanggal sama. Untuk selisih tanggal, catat selisih hari dan bukti bahwa area sampel masih sebanding. Aturan toleransi numerik ditetapkan setelah meninjau ketersediaan rujukan pada tahap 3, sebelum label penuh dan skor metode. Jika kesebandingan tutupan tidak dapat didukung, keluarkan sampel dari evaluasi utama. Riwayat luasan tahunan dan peta dari tanggal lain dapat memberi konteks lokasi, tetapi belum menetapkan kelas setiap piksel pada tanggal target.

Setiap waduk uji diusahakan memiliki sampel keempat kelas serta kondisi pengamatan yang ditetapkan. Catat kelas dan kondisi yang tersedia. Jika suatu kelas tidak tersedia, nyatakan bahwa evaluasi kelas final di lokasi itu tidak lengkap. Data latih B/C harus memiliki semua kelas.

Prioritaskan pemeriksaan kelayakan keramba pada grid kandidat. Sebelum percontohan label dimulai, catat kriteria penerimaan dan batas operasional yang akan dipakai. Kriteria mencakup keberadaan rujukan independen bertanggal sesuai, keterwakilan keramba pada grid analisis tanpa dominasi piksel campuran yang ambigu, sebaran poligon/blok yang dibutuhkan dan tingkat kesepakatan dua pemberi label. Ambang jumlah blok serta kesepakatan belum ditetapkan dan harus ditulis sebelum hasil percontohan dibuka.

Jika keramba tidak dapat dilabeli memadai, tinjau citra beresolusi lebih tinggi atau lokasi lain. Pengubahan keramba menjadi mask poligon pendamping atau penggabungan label merupakan usulan cadangan yang memerlukan keputusan pengguna karena mengubah keluaran empat kelas. Jika poligon rujukan dipakai sebagai mask, laporkan asalnya dan jangan mengklaim pengenalan keramba otomatis.

Kecocokan tanggal rujukan boleh ditetapkan per kelas jika bukti perubahan objek mendukung. [ESA GDA](https://gda.esa.int/story/understanding-the-planning-challenges-for-floating-solar-pv-in-indonesia/) menyatakan jumlah dan lokasi keramba di waduk kajiannya dapat berubah. Jadi kestabilan setiap sampel harus diperiksa, termasuk pemindahan, perubahan struktur dan gulma di sekitarnya. Pada Google Earth, tanggal pilihan historis dan rentang tanggal mosaik bukan jaminan tanggal yang sama untuk seluruh area; catat tanggal/penyedia dan cakupan pada setiap lokasi sampel. Peta tahunan atau ilustrasi paper tidak langsung menjadi label piksel.

Pemeriksaan visual Cirata menunjukkan calon tutupan hijau berdekatan atau bercampur dengan pola keramba. Keputusan pengguna 13 November 2026 adalah memisahkan bagian yang dapat dirujuk per piksel, lalu memberi 99 pada bagian yang belum pasti. Seluruh petak tidak otomatis menerima kelas dominan. Jika keramba dan gulma belum dapat dipisahkan pada satu piksel analisis, tandai ambigu; jangan memecahnya secara semu melalui pembesaran tampilan. Periksa juga objek lain seperti panel surya terapung ketika menetapkan domain; objek di luar empat target tidak dipaksa menjadi salah satu kelas. Ketersediaan contoh visual belum membuktikan bahwa seluruh kelas dapat dilabeli konsisten atau dipisahkan otomatis.

Pada akhir tahap 3 lakukan pemeriksaan kelayakan awal. Ulangi setelah pelabelan percontohan. Jika hanya dua waduk layak, batasi uji transfer ke satu waduk. Jika satu waduk layak, revisi pertanyaan menjadi evaluasi dalam lokasi sebelum eksperimen. Jika air keruh atau rujukan kelas tidak dapat diperoleh, kembali ke seleksi data atau revisi target dengan alasan tertulis.

## 7. Pemilihan sampel dan pelabelan

**KEPUTUSAN PENGGUNA 13 November 2026.** Unit keputusan campuran adalah piksel analisis 10 m. Terima kelas pada bagian yang dapat didukung oleh rujukan. Gulma di sekitar keramba tetap target kelas 2 ketika terkonfirmasi; keramba kelas 3 memerlukan bukti struktur yang sesuai. Bila beberapa objek masih bercampur atau subkelas tidak dapat dipastikan, gunakan 99 dengan alasan. Nilai indeks tidak menghasilkan label rujukan. Catatan usulan petak dan konfirmasi lama dipertahankan; review piksel mengesampingkan usulan petak pada bagian terkait.

**FAKTA audit saat ini.** G02/G04/K01 masih memiliki 75 piksel review 99. Sisa 725 dari 800 piksel tetap usulan, belum ground truth final. Batas kandidat OSM mencakup 621/800 piksel dan hanya 58/200 sampel keruh. Domain belum diterima untuk evaluasi empat kelas. Lengkapi batas genangan bertanggal, rujukan dan peninjau kedua sebelum mengunci label. Bukti ada di hasil/pemeriksaan_data/pemeriksaan_domain_waduk.json dan peninjauan_label_campuran.json.

1. Bentuk cakupan area dengan rujukan yang layak. Pilih sampel evaluasi tanpa melihat indeks atau prediksi, dengan pengacakan pada strata waduk, tanggal, dan kelas dari rujukan independen bila kelas dapat dipetakan lebih dulu.
2. Lakukan percontohan pada subset yang mencakup seluruh kelas final dan contoh batas yang meragukan. Dua anggota melabeli subset sama secara independen. Laporkan jumlah sampel, persentase kesepakatan dan tabel silang label, termasuk pilihan ambigu.
3. Bahas perbedaan menggunakan rujukan, revisi aturan yang tidak konsisten, dan tetap catat kesepakatan awal sebelum diskusi. Keluarkan sampel yang tetap meragukan. Perbaikan aturan dilakukan sebelum label penuh.
4. Catat sample_id, polygon_id, spatial_block_id, waduk, ID dan tanggal Sentinel-2, sumber/tanggal rujukan, selisih hari, kelas, pemberi label, keyakinan dan alasan, kelompok data, serta alasan pengecualian.
5. Gunakan kriteria penerimaan percontohan yang sudah ditulis sebelum pelabelan percontohan. Setelah hasilnya diperiksa, tetapkan target jumlah blok untuk dataset penuh per kelas/waduk, sebelum label penuh dan evaluasi. Bedakan kriteria kelayakan percontohan dari target pengumpulan dataset penuh. Hitung kebutuhan kerja serta penyebaran kelas dan laporkan jumlah aktual, target serta kekurangannya. Piksel dari satu poligon tetap merupakan satu hamparan untuk penilaian cakupan spasial.

Target jumlah blok dan toleransi tanggal adalah keputusan operasional tahap 3-5 yang memerlukan pengamatan data. Protokol tidak menganggap angka tertentu sebagai jaminan ketelitian sebelum percontohan.

Jika kelas langka diambil lebih banyak, catat desain dan laporkan hasil sebagai kinerja pada sampel yang dipilih. Estimasi kinerja untuk seluruh luas waduk memerlukan bobot sampling yang sesuai. Metrik proyek utama dibatasi pada sampel evaluasi. Sampel yang ditemukan melalui pencarian indeks boleh digunakan untuk pengembangan atau analisis kasus dan diberi penanda terpisah.

## 8. Pembagian spasial dan penguncian sebelum uji

Bagilah poligon atau blok pengembangan menjadi latih dan validasi. Jaga poligon serta blok yang sama tetap dalam satu kelompok, termasuk ketika area yang sama muncul pada beberapa tanggal. Jarak pemisahan ditetapkan dengan memperhitungkan jendela GLCM terbesar yang dicoba agar lingkungan piksel tidak bertumpang tindih lintas kelompok. Catat jarak dalam meter. Pemisahan ini membatasi kebocoran lokal dan belum menjamin independensi seluruh kondisi lingkungan.

Waduk uji disisihkan dari pemilihan parameter. Rujukan uji dapat disiapkan untuk menilai kelayakan label, tetapi label dan skor uji tidak digunakan untuk memilih fitur, ambang, atau model. Simpan konfigurasi terkunci sebelum evaluasi akhir.

Daftar yang dikunci mencakup daftar citra, pembagian sampel, definisi label, fitur spektral, parameter GLCM, normalisasi, model, bobot, variasi ambang A, metrik, dan aturan mask. Parameter GLCM mencakup kanal sumber, ukuran jendela dalam piksel dan meter, kuantisasi, rentang nilai, jarak, arah, cara menggabungkan arah, serta fitur yang dihitung.

## 9. Evaluasi dan kriteria keberhasilan

Utamakan precision, recall dan F1 alga/gulma serta proporsi air keruh dan keramba yang salah diprediksi alga/gulma. Precision menunjukkan berapa prediksi alga/gulma yang benar, sedangkan recall menunjukkan berapa alga/gulma rujukan yang ditemukan. F1 merangkum keduanya. Sajikan confusion matrix empat kelas dengan baris rujukan dan kolom prediksi, precision/recall/F1 tiap kelas serta macro-F1 sebagai pelengkap. Gunakan sampel valid bersama dan laporkan jumlah blok, poligon, piksel serta tanggal. Metrik tidak terdefinisi diberi penanda dan alasannya. Definisi metrik mengikuti [dokumentasi](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

Hitung juga kesalahan air keruh dan keramba yang diprediksi sebagai kelas alga/gulma. Laporkan pembilang dan penyebut setiap proporsi. Jika kelompok target biologis digabung untuk analisis biner, tuliskan persis label anggotanya. Keramba dengan gulma perlu aturan campuran tersendiri.

Laporkan hasil per waduk dan per kondisi pengamatan. Bandingkan preprocessing dan ablasi fitur pada sampel yang sama, dengan daftar kondisi ditetapkan sebelum hasil uji dibuka. Jika cakupan berbeda, laporkan akurasi pada irisan sampel valid sekaligus luas/cakupan yang hilang. Cakupan yang berkurang tidak disembunyikan oleh skor yang lebih tinggi.

Target minimum F1/recall dan cakupan belum ditetapkan. Tetapkan berdasarkan tujuan serta percontohan pada data pengembangan sebelum evaluasi akhir. Hasil eksperimen harus menyatakan batas kinerja, termasuk saat target tidak tercapai.

## 10. Ketidakpastian dan analisis kesalahan

Audit per piksel pada hasil/analisis_kesalahan memakai prediksi bagian luar (OOF) dan threshold yang dipelajari dari latih fold terkait. Pisahkan ketidakcocokan aturan biner, prediksi empat kelas, dan keputusan abstensi; jangan menyebut jumlah positif indeks pada kelas keramba sebagai jumlah kesalahan model empat kelas. Catat juga aturan model fit ulang karena threshold dapat berbeda dari fold validasi. Kasus yang ditemukan melalui kesalahan adalah data pengembangan, bukan sampel uji independen. Audit tidak mengesahkan label atau melatih ulang model acuan; ia hanya menghitung ulang model fold di memori untuk mencocokkan prediksi/skor.

Gunakan blok spasial sebagai kelompok pengambilan ulang bila estimasi interval dilakukan. Dalam setiap waduk, ambil ulang blok dengan pengembalian dan gunakan blok terpilih yang sama untuk B dan C. Hitung ulang metrik dari sampel dalam blok terpilih sesuai definisi metrik yang dipakai. Kelompokkan semua tanggal pada area spasial sama dalam satu blok. Pertahankan strata sampling jika desain memakai strata dan dokumentasikan pembobotannya.

**KEPUTUSAN RANCANGAN.** Jika hasil percontohan mendukung cakupan blok yang memadai, gunakan 2.000 pengulangan dan interval persentil 95% untuk perubahan B ke C, dengan seed tetap yang dicatat. Angka ini adalah pilihan prosedur proyek. Interval bersyarat pada sampel dan model yang telah dilatih. Interval ini tidak mencakup seluruh ketidakpastian pelabelan atau pelatihan. Catat pengulangan dengan penyebut nol. Jika jumlah blok sangat sedikit atau pengulangan tidak mendukung estimasi stabil, laporkan jumlah dan rentang hasil antarblok serta keterbatasannya tanpa mengklaim kepastian peningkatan.

Untuk setiap contoh kesalahan, simpan waduk, tanggal, sumber/selisih tanggal label, fitur relevan, kedekatan tepian, kondisi pengamatan, dan prediksi B/C serta A jika dijalankan. Indikasi visual adalah deskripsi pengamat sampai ada pengukuran pendukung. Jangan menyimpulkan sedimen atau glint sebagai penyebab hanya dari satu nilai band.

## 11. Aturan membaca hasil dan perubahan rencana

Jika suatu konfigurasi memperbaiki satu kelas tetapi memperburuk kelas lain, laporkan keduanya. Kesimpulan dibatasi pada model, data dan kondisi yang diuji. Awan tebal diberi status tidak teramati dengan tanggal pengamatan, selang waktu dan cakupan data. Data tanggal lain yang dipakai sebagai pengganti harus diberi tanggal sumber.

Perubahan setelah membaca skor uji merupakan eksplorasi. Pilihan yang dibuat dari skor tersebut memerlukan evaluasi independen baru. Identitas spesies, kualitas air dan akibat biologis memerlukan bukti yang sesuai.

## 12. Status dan pekerjaan berikutnya

Rancangan tahap 1 versi 2.8 sudah diselaraskan dengan empat kelas, pengujian gangguan, lokasi pilihan pengguna dan rekomendasi tahun utama 2025. Pemeriksaan contoh citra sudah dimulai; definisi operasional, kecukupan label dan sensor, serta target angka akurasi menunggu percontohan. Tahap 2 masih memerlukan penetapan metode koreksi dan konfigurasi eksperimen yang dapat diimplementasikan. A adalah pembanding biner tambahan yang belum lengkap.

Langkah berikutnya adalah review usulan domain/label dan pengumpulan rujukan independen, kemudian penguncian eksperimen final. ML eksploratif tahap tubes sudah berjalan; hasilnya menunggu verifikasi. Mask kualitas dua mode tersedia; kriteria/koreksi glint masih terbuka. A opsional dan masih menunggu definisi q. Implementasi temporal serta indikator dampak memerlukan data yang sesuai. Status singkat mengikuti [progres](PROGRES_PROYEK.md).
