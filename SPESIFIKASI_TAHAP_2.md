# Spesifikasi Tahap 2 - Data, Indeks, dan Fitur Spektral

Versi 2.1, 19 November 2026. ML dan revisi tahap tubes diizinkan pengguna. Implementasi B/C, pembanding RF, aturan latih dan keluaran review tersedia di hasil/ml_tubes serta hasil/review_tubes. Empat kelas tetap; keramba ungu tanpa bounding box. Kecukupan sensor, domain dan rujukan untuk evaluasi final belum terbukti.

Konfigurasi B delapan fitur; C menambah contrast, dissimilarity, homogeneity pasangan B8 horizontal/vertikal jarak satu piksel, serta simpangan baku lokal B8 terkuantisasi (bukan GLCM). Jendela 5x5, 16 tingkat, persentil 1-99 latih bersama B/C. LR L2 berbobot kelas seimbang, lambda=1, standardisasi latih, Newton maksimal 100 iterasi, toleransi gradien 1e-7. RF pembanding scikit-learn: 64 pohon, max_depth=6, min_samples_leaf=5, max_features=sqrt, class_weight=balanced, seed=42. Pemilihan keluarga memakai bagian dalam saja; LR cadangan jika kelas hilang. Hasil memilih LR untuk peta B/C. Pembagian empat bagian lama dipertahankan dan diperiksa sebelum ditimpa.

Aturan biner dipelajari pada data latih bagian luar dari NDVI {0;0,05;0,1;0,2;0,3;0,4} dan FAI {0,003;0,005;0,01;0,02}, recall latih minimal 0,95, lalu F1, positif palsu keramba lebih rendah dan threshold lebih sederhana. Nilai akhir seluruh pengembangan NDVI>0,4 DAN FAI>0,003. Ini pilihan terbatas pada data sementara, bukan ambang universal atau metode Pu A.

Flag review tetap: skor maksimum <0,70 (bit 1), selisih dua skor <0,15 (bit 2), di luar semua envelope kelas latih delapan fitur spektral (bit 4), B/C berbeda (bit 8), zona objek lain (16), masukan/lingkungan tidak valid (32). Envelope memakai min-max latih tiap kelas dengan tambahan 25% rentang per fitur. Skor belum dikalibrasi, envelope bukan uji kepastian. Kandidat mentah dan prediksi lolos review disimpan terpisah; 99 tidak menjadi kelas air. Recall terhadap seluruh rujukan tetap menyertakan abstensi.

Demonstrasi PCD tambahan memakai MNDWI=(B3-B11)/(B3+B11)>0 dan sinyal NDVI>0 DAN FAI>0,003 di dalam OSM kandidat, dengan opening biner kotak 3x3. Usulan domain per tanggal = kualitas ketat DAN lingkungan OSM 200 m DAN (MNDWI>0 ATAU (di dalam OSM DAN prediksi C kelas 2/3)). Semua angka adalah aturan demonstrasi untuk review; belum menjadi batas genangan, label objek, atau metode A/Pu. Hasil turunan disimpan terpisah, tidak mengganti domain/label aktif. Perluasan berdasarkan C di luar OSM ditolak setelah inspeksi visual karena memasukkan vegetasi darat. Zona pola persegi besar Cirata 2025 diberi flag review dan 99 pada peta operasional sementara, tanpa mengubah skor validasi.

Status rancangan final masih parsial untuk kelayakan empat kelas dan eksperimen gangguan. B merupakan baseline empat kelas, C menguji tambahan tekstur, sedangkan A merupakan pembanding biner tambahan. Eksperimen B/C eksploratif sudah dijalankan dengan parameter tetap. Kelayakan data, metode koreksi glint beserta level inputnya, serta konfigurasi eksperimen final masih perlu dituntaskan. A belum dijalankan karena rumus, pasangan band, dan tanda indeks ketiganya belum teridentifikasi dari sumber yang diperiksa. Hasil eksploratif tersedia; hasil evaluasi final belum tersedia.

## 1. Hubungan dengan protokol

Dokumen ini merinci kebutuhan teknis untuk [protokol tahap 1](PROTOKOL_TAHAP_1.md). KEPUTUSAN RANCANGAN dalam dokumen ini adalah pilihan implementasi kelompok yang disertai alasan. FAKTA merujuk pada sumber primer yang sudah diperiksa. ASUMSI tentang manfaat fitur dan keterterapan model tetap diuji pada data proyek.

Spesifikasi mendukung deteksi alga/gulma melalui pemisahan empat kelas: air relatif jernih, air keruh, alga/gulma dan keramba. Pemantauan perubahan mendukung prototipe prioritas pemeriksaan waduk. Validasi dampak memerlukan data tambahan sesuai protokol.

Alur kandidat adalah citra per tanggal, pemeriksaan dan mask kualitas, penyelarasan grid serta konversi reflektansi, pengolahan gangguan yang ditetapkan, perhitungan fitur, lalu klasifikasi. Metode koreksi harus menyebut level produk dan satuan input sesuai sumbernya. Jika metode yang dipilih memerlukan produk lain, revisi daftar masukan serta urutan pengolahan sebelum implementasi. Skema koreksi glint belum dikunci.

## 2. Hasil pemeriksaan Pu dan sumber indeks

| Temuan | Status dan bukti | Dampak implementasi |
|---|---|---|
| Pu memakai surface reflectance Sentinel-2 dari GEE | FAKTA, Bagian 2.2 halaman 3 [S1] | Pilih produk surface reflectance untuk proyek |
| Ekstraksi memakai NDVI, FAI dan notasi NDWI_R-SWIR | FAKTA, Bagian 3.1.1 dan Gambar 3 halaman 5 [S1]. Gambar 2 dan 3 diperiksa langsung dari gambar tertanam PDF | Pertahankan notasi sumber sampai rumus teridentifikasi |
| Teks menyebut NDVI > -0,1 dan Gambar 3 menyebut NDVI > 0 | FAKTA [S1] | Rencanakan A-Teks dan A-Gambar terpisah |
| FAI > 0,003 dan indeks ketiga > 0 di pohon | FAKTA [S1] | Angka ini belum cukup untuk menjalankan pohon tanpa rumus indeks ketiga |
| Definisi NDVI menggunakan NIR dan merah | FAKTA, dokumentasi USGS [S2] | Rumus untuk proyek dapat ditetapkan |
| Hu mendefinisikan FAI dari NIR dikurangi garis dasar merah-SWIR | FAKTA, Hu (2009), Persamaan 4 [S3] | Terapkan konsep pada band Sentinel-2 dengan pemetaan proyek yang dinyatakan |
| PDF Pu tidak memberikan rumus eksplisit dan pemetaan band Sentinel-2 untuk ketiga indeks di bagian metode yang diperiksa | FAKTA tentang isi sumber yang diakses [S1] | Dilarang menyebut pemetaan band proyek sebagai reproduksi persis |
| Oyama memakai NDWI4,5 berbasis NIR/SWIR pada Landsat untuk membedakan bloom dari makrofita | FAKTA dari halaman artikel primer yang terindeks [S8] | Temuan itu belum membuktikan bahwa indeks ketiga Pu sama persis |
| Lampiran belum berhasil diakses | FAKTA tentang pemeriksaan 5 November 2026 [S9] | Isi lampiran belum dapat dikutip |

Koreksi istilah percakapan sebelumnya. Penyebutan indeks ketiga sebagai “merah-SWIR” terlalu pasti. PDF memberi notasi NDWI_R-SWIR, tetapi formula dan arti operasional notasi itu belum berhasil dipastikan. Jangan menurunkan rumus hanya dari nama. NDWI hijau-NIR dan indeks NIR-SWIR memiliki definisi berbeda. Mengganti indeks ketiga dengan salah satunya akan menghasilkan metode adaptasi baru yang harus diberi identitas serta alasan tersendiri.

**PERLU VERIFIKASI yang tersisa.** Rumus, tanda, dan band indeks ketiga Pu. Pencarian berikutnya memerlukan lampiran, implementasi penulis, atau definisi yang dapat ditelusuri jelas ke metode tersebut. Jika sumber tidak tersedia, revisi rancangan pembanding secara eksplisit sebelum eksperimen. Jangan mengubah rumus berdasarkan skor waduk uji.

## 3. Produk dan band yang disiapkan

**KEPUTUSAN RANCANGAN SEMENTARA.** COPERNICUS/S2_SR_HARMONIZED menjadi produk dasar kandidat untuk B/C pada citra per tanggal. Alasannya adalah kesesuaian jenis produk dengan Pu serta penanganan perbedaan baseline di koleksi harmonized. Komposit median lintas tanggal akan mengubah objek yang dibandingkan dengan label per tanggal, sehingga analisis inti menggunakan satu rekaman akuisisi.

**FAKTA.** Katalog GEE mencantumkan faktor skala 0,0001 untuk band SR, resolusi B2/B3/B4/B8 sebesar 10 m dan B11/B12 sebesar 20 m. Koleksi harmonized menyelaraskan pergeseran DN pada produk dengan baseline 04.00 atau lebih baru. [S4]

| Band | Penggunaan proyek | Penanganan pada grid 10 m |
|---|---|---|
| B2 | Reflektansi biru dalam fitur B | Pertahankan grid jika sudah selaras |
| B3 | Reflektansi hijau dalam fitur B | Pertahankan grid jika sudah selaras |
| B4 | Merah, fitur B, NDVI dan FAI | Pertahankan grid jika sudah selaras |
| B8 | NIR, fitur B, NDVI dan FAI, kanal sumber tekstur C | Pertahankan grid jika sudah selaras |
| B11 | SWIR1, fitur B dan FAI | Interpolasi bilinear dari 20 m ke 10 m |
| B12 | SWIR2 dalam fitur B | Interpolasi bilinear dari 20 m ke 10 m |
| SCL | Mask kualitas dan audit | Nearest neighbor |

Enam band reflektansi tersebut merupakan calon kebutuhan B/C untuk diuji terhadap target terbaru. Kebutuhan band serta produk tambahan mengikuti metode koreksi yang dipilih dan, jika dilakukan, definisi indeks ketiga A. B8 dipilih untuk mempertahankan informasi spasial NIR asli pada 10 m. B8A adalah band berbeda pada 20 m, sehingga penggantian B8 dengan B8A memerlukan perubahan nama konfigurasi serta koefisien FAI. B12 disiapkan sebagai informasi spektral tambahan yang sama untuk B dan C.

## 4. Skala dan nilai numerik

Untuk masukan GEE COPERNICUS/S2_SR_HARMONIZED, konversikan setiap band SR menggunakan rho = DN x 0,0001 sebelum menghitung FAI. Simpan Float32 dan catat bahwa skala sudah diterapkan. Jika file input sudah berupa reflektansi, gunakan langsung. Jangan menerapkan skala dua kali atau mengurangi offset 1000 lagi pada koleksi harmonized. Simpan ID produk dan metadata baseline untuk audit. [S4]

**FAKTA audit Earth Search 12 November 2026.** Metadata aset dapat mencantumkan offset=-0,1 meskipun item memiliki earthsearch:boa_offset_applied=true dan COG sudah dikurangi 1000 DN. Pemeriksaan band merah pada koordinat sama di COG dan JP2 asal mengonfirmasi COG/JP2 = 144/1144 untuk Cirata 5 Mei 2025, 261/1261 untuk Saguling 24 Juli 2025, 397/1397 untuk Jatiluhur 5 September 2025 dan 464/1464 untuk Cirata 22 Juni 2026. Untuk keempat aset COG yang diperiksa, SR = nilai COG × 0,0001 setelah mask nodata, sedangkan JP2 asal memerlukan pengurangan 1000 DN sebelum skala. Stack lokal semula mengurangi 0,1 lagi. Pada 13 November 2026, keenam band optik valid pada empat TIFF telah diperbaiki dengan menambah 0,1, tanpa mengubah SCL dan lokasi nodata. Koreksi numerik awal dilakukan pada stack tersimpan. Audit cakupan berikutnya mengunduh ulang crop COG pada tanggal/produk sama dengan ROI diperluas. Audit 216 nilai COG dan 8 pasangan merah/NIR JP2 diulang pada grid baru, semuanya lulus. SCL overlap identik; band 10 m overlap cocok dengan galat < 0,0000002. SWIR diresampling ulang. JP2 dipakai untuk verifikasi sampel, bukan sumber unduhan penuh dataset. Ketentuan lama yang langsung mengikuti offset aset terlalu umum. Simpan metadata tingkat item/aset serta perbandingan dengan sumber asli untuk produk lain sebelum memilih konversi. Pemeriksaan lanjutan mencakup sembilan posisi per ROI pada enam band, total 216 nilai COG, serta delapan pasangan merah/NIR COG–JP2. Semua nilai lokal yang diperiksa cocok setelah koreksi, dengan galat kurang dari 0,00000002 SR. SWIR diperiksa menggunakan penyelarasan bilinear yang sama dengan stack. Bukti dan URL sumber ada di hasil/pemeriksaan_data/verifikasi_reflektansi_sumber.json. Pembentuk stack dan fungsi konversi sudah disesuaikan; riwayat produk lain tetap harus diperiksa. TCI tetap dipakai sebagai tampilan. [Penjelasan pengembang mengenai perubahan offset COG](https://github.com/Element84/earth-search/discussions/26), [laporan ketidakkonsistenan metadata pada repositori penyedia](https://github.com/Element84/earth-search/issues/71).

**KEPUTUSAN RANCANGAN.** Gunakan nilai reflektansi ilmiah, tanpa peregangan tampilan RGB. Pertahankan nilai finite yang tidak ditandai rusak oleh kualitas produk, termasuk nol. Jangan memakai nilai negatif NDVI/FAI sebagai alasan mengecualikan air. Catat distribusi dan nilai reflektansi di luar rentang yang lazim untuk pemeriksaan kualitas, tanpa otomatis memotong nilai ke 0-1. Ambang FAI 0,003 diterapkan pada reflektansi yang telah diskalakan.

Bedakan nol valid dari nodata. Saat menyimpan GeoTIFF gunakan nodata -9999 dan mask valid terpisah. Ganti nodata menjadi mask sebelum menghitung rumus. Alasan pemisahan adalah mencegah nodata menjadi angka fitur yang dipelajari model.

## 5. Grid dan urutan resampling

**KEPUTUSAN RANCANGAN SEMENTARA.** Gunakan grid analisis 10 m dengan CRS proyeksi lokal dari band B8 pada citra acuan waduk. Pilih citra acuan sebagai akuisisi paling awal dalam daftar citra yang diterima, sebelum melihat skor metode. Simpan CRS dan affine transform grid acuan. Semua tanggal, band dan label dalam waduk tersebut mengikuti grid ini. Waduk berbeda boleh memakai zona UTM lokal berbeda dengan ukuran piksel tetap 10 m. Hindari memaksakan EPSG:32748 pada semua waduk Indonesia.

**FAKTA.** Dokumentasi GEE menjelaskan bahwa scale saja tidak menetapkan asal grid dan menyarankan CRS serta crsTransform untuk mencocokkan grid. GEE mendukung bilinear untuk reproyeksi dan melakukan nearest neighbor secara default. [S5, S6]

**KEPUTUSAN RANCANGAN.** Gunakan bilinear untuk band kontinu yang perlu direproyeksi, dan nearest neighbor untuk SCL serta raster kelas/mask. Terapkan mask kualitas pada data sumber sebelum interpolasi dan hitung indeks setelah seluruh band selaras. Catat piksel yang kehilangan dukungan sumber valid. Pemilihan bilinear bertujuan menghasilkan transisi kontinu pada band SWIR. Pembesaran grid SWIR ke 10 m tetap membawa informasi asal 20 m. Tekstur C diambil dari B8 agar manfaat GLCM tidak semata-mata berasal dari interpolasi SWIR.

Ekspor konteks 100 m di luar batas area kajian untuk menghindari pemotongan penyimpanan terlalu dekat tepian. Buffer ini merupakan keputusan penyimpanan awal. Jika kandidat jendela tekstur kelak membutuhkan konteks lebih besar, perluas ekspor sebelum eksperimen. Pusat prediksi dan aturan penggunaan lingkungan tekstur tetap mengikuti domain waduk dan kualitas data.

## 6. Rumus yang sudah ditetapkan

Misalkan r4, r8 dan r11 adalah reflektansi B4, B8 dan B11 pada grid yang sama.

    NDVI_B8_B4 = (r8 - r4) / (r8 + r4)

Definisi rasio berasal dari sumber [S2]. Pemetaan Sentinel-2 B8/B4 adalah keputusan proyek berdasarkan fungsi band di katalog [S4].

**KEPUTUSAN RANCANGAN adaptasi FAI.** Gunakan panjang gelombang nominal tetap 665, 835 dan 1610 nm untuk B4, B8 dan B11 agar formula konsisten lintas citra. Angka ini mendekati pusat band yang tercantum di katalog GEE untuk Sentinel-2A/B. Ini konvensi proyek, dengan batas bahwa bentuk respons spektral sensor berbeda dari MODIS asli.

    k = (835 - 665) / (1610 - 665) = 0,179894179894...
    baseline = r4 + (r11 - r4) x k
    FAI_B8_B4_B11 = r8 - baseline

FAI tidak dinormalisasi. Bila seluruh reflektansi dikalikan 10000, nilai FAI juga menjadi 10000 kali. NDVI tetap sama bila pembilang dan penyebut sama-sama diskalakan. Jangan memasukkan 865 nm sebagai panjang gelombang B8 dalam konfigurasi ini. Nilai sekitar 865 nm berkaitan dengan B8A dalam tabel katalog.

**KEPUTUSAN RANCANGAN numerik.** Untuk rasio, mask keluaran jika penyebut absolut <= 0,000001 atau nilai masukan tidak finite. Angka ini penjaga pembagian numerik proyek. Laporkan jumlah piksel yang terpengaruh. Jangan menambahkan epsilon ke semua penyebut karena itu mengubah nilai valid. Gunakan operasi eksplisit atau expression.

**FAKTA.** ee.Image.normalizedDifference dapat memask nilai masukan negatif secara otomatis. Expression memungkinkan perilaku mask ditetapkan secara eksplisit. [S7]

## 7. Aturan A dan batas pelaksanaannya

Struktur yang terkonfirmasi dari Gambar 3 dan teks dapat ditulis berikut dengan q mewakili indeks ketiga yang belum terdefinisi.

    A_Gambar = (q > 0) OR (NDVI > 0) OR (FAI > 0,003)
    A_Teks = (q > 0) OR (NDVI > -0,1) OR (FAI > 0,003)

Gunakan perbandingan ketat > sesuai sumber. Ketika salah satu masukan diperlukan tidak valid, tandai hasil A tidak valid pada penilaian bersama. Jangan membiarkan nodata otomatis menjadi prediksi air.

**Batas yang harus dijaga.** q belum boleh diganti dengan formula berdasarkan dugaan. Evaluasi A-Gambar/A-Teks belum dapat dimulai. Penghilangan q juga menghasilkan baseline berbeda dan memerlukan identitas serta revisi protokol. Aturan yang telah dikonfirmasi cukup untuk menentukan variasi ambang NDVI, tetapi belum cukup untuk menyatakan reproduksi atau adaptasi tiga indeks A sudah siap dijalankan.

Sesudah q terdefinisi, simpan first_positive_rule untuk mencatat indeks pertama yang menandai positif sesuai urutan pohon. Hasil biner OR tetap sama untuk piksel yang memiliki semua indeks valid, terlepas dari urutan. A-Kalibrasi tetap opsional dan baru bisa dirancang setelah seluruh rumus A jelas.

## 8. Calon fitur B untuk implementasi awal

**KEPUTUSAN RANCANGAN SEMENTARA.** Delapan fitur berikut menjadi kandidat awal B, dengan urutan tetap pada implementasi yang memakai konfigurasi ini.

    [B2_sr, B3_sr, B4_sr, B8_sr, B11_sr, B12_sr,
     NDVI_B8_B4, FAI_B8_B4_B11]

Enam reflektansi memberi informasi warna dan respons NIR/SWIR. NDVI dan FAI menambahkan transformasi spektral yang relevan dengan tujuan ekstraksi tutupan. Pilihan ini menjaga konfigurasi dasar tetap ringkas dan bisa dihitung tanpa menebak indeks ketiga Pu. Kedua indeks memberi transformasi nonlinear pada band asal. Jika kelak B/C mengungguli A, tetap tafsirkan sebagai perbedaan pendekatan, sesuai protokol.

**ASUMSI.** Delapan fitur ini menyediakan informasi yang cukup untuk membedakan kelas final pada data yang dipilih. Pengujiannya melalui validasi pengembangan dan evaluasi waduk terpisah. Nama waduk, koordinat dan tanggal tidak menjadi fitur klasifikasi agar perbandingan berfokus pada spektral dan tekstur.

Kandidat awal B/C memakai standardisasi dan regresi logistik L2 sesuai protokol. Delapan kolom yang sama dimasukkan ke C, kemudian C menambahkan fitur GLCM dari B8. Parameter jendela, kuantisasi dan fitur tekstur dipilih pada data pengembangan pada tahap eksperimen. Tahap 2 hanya menetapkan kanal sumber teksturnya.

## 9. Mask kualitas dan domain waduk

**FAKTA.** SCL memisahkan kelas rusak atau jenuh, bayangan, vegetasi, tanah, air, awan dan salju. Definisi angka kelas ada di katalog GEE. [S4]

**KEPUTUSAN RANCANGAN mask dan flag.** Simpan data sumber dan SCL sebelum mask ketat. Buat dua mode yang diproses serta dilaporkan terpisah.

| Mode | Aturan kandidat | Tujuan |
|---|---|---|
| Ketat | Mask SCL 0/1/3/8/9/10/11, nodata, band wajib hilang dan buffer 20 m dari SCL 3/8/9/10 | Hasil utama pada area yang lolos pemeriksaan kualitas |
| Diagnostik gangguan | Mask SCL 0/1/8/9/11, nodata dan band wajib hilang. Pertahankan SCL 3/10 serta zona buffer sebagai flag, tanpa otomatis menganggapnya pengamatan permukaan yang layak | Uji kondisi bayangan/cirrus yang masih memiliki informasi dan label rujukan independen |

Buffer 20 m adalah pilihan awal untuk mask ketat, dengan luas yang dikeluarkan dilaporkan. Pada mode diagnostik, simpan flag SCL 3, SCL 10, jarak/buffer ke awan/bayangan, dan keputusan kelayakan rujukan. Jika informasi atau rujukannya tidak cukup, tandai tidak teramati/ambigu dan keluarkan dari metrik kelas dengan alasan. SCL 8/9 tetap dikeluarkan pada rancangan awal ini. Menambahkan seluruh kelas awan ke analisis permukaan memerlukan protokol rujukan baru.

SCL 10 bernama cirrus dalam katalog. Status itu sendiri belum menetapkan bahwa cirrus cukup tipis untuk klasifikasi permukaan. Simpan kualitas pengamatan dan keyakinan label secara terpisah. Pertahankan SCL 2/4/5/6/7 dalam batas waduk sambil menandai 2/7 untuk pemeriksaan. Gunakan domain waduk dan rujukan, karena SCL 6 saja bisa membuang vegetasi terapung atau keramba.

Tabel SCL tidak menyediakan kelas sun glint. Penandaan glint memakai flag terpisah. Untuk peninjauan awal gunakan poligon dugaan glint yang ditetapkan tanpa melihat prediksi, disertai dasar interpretasi dan pemeriksa kedua. Kecerahan atau SWIR tinggi saja belum membuktikan glint. Sebelum uji koreksi, pilih kriteria glint dari metode yang sumber dan inputnya sesuai, atau laporkan analisis sebagai kondisi dugaan glint secara visual. Pisahkan label objek dari penetapan kondisi pengamatan.

Domain waduk menggunakan batas yang diperiksa terhadap tanggal citra. Kandidat saat ini berasal dari OSM Cirata 551779, Saguling 296847, Jatiluhur 6495627 serta konteks inlet Cirata 20311038. Snapshot/versi disimpan di dataset/batas_waduk. Keterhubungan inlet dibuktikan oleh garis batas bersama sekitar 76,73 m; penemuan sumber ini dipicu audit label dan dicatat sebagai eksplorasi. Waktu edit OSM bukan tanggal pengukuran garis air. Grid diperluas sampai seluruh poligon kandidat tercakup, dengan ukuran baris x kolom Cirata 1683 x 1578, Saguling 1449 x 2252, Jatiluhur 2185 x 2036. Mask domain masing-masing 3 band 0/1: dalam poligon, interior minimal 20 m dari batas, zona ±20 m. Zona ini pilihan operasional, bukan ketelitian batas terukur.

Pada 32 petak Cirata 2025, kandidat mengeluarkan 179/800 piksel dan hanya mencakup 58/200 sampel keruh. Karena konflik peta–citra/label belum selesai, domain belum menjadi mask akhir NDVI/FAI. Indeks tetap mempertahankan seluruh ROI untuk pemeriksaan. Jangan menyatakan piksel di luar peta pasti daratan atau memperluas batas hanya untuk memasukkan semua label. Sumber batas © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright).

Keputusan pengguna mengenai campuran mengikuti pemisahan per piksel bila didukung rujukan; sisanya 99. G02/G04/K01 mencatat 75 piksel ambigu. Geometri/usulan petak dan konfirmasi pengguna dipertahankan; rasterisasi menerapkan review piksel sesuai koordinat fisik. Statistik mean_fai memakai satuan reflektansi. Label masih belum siap untuk evaluasi akhir.
 Pisahkan daratan, bangunan dan objek di luar target berdasarkan aturan domain/label final. Pertahankan keramba valid sebagai kelas pembeda pada protokol v2.8. Jangan menghapus keramba dari domain atau label latih/uji. Definisi operasional alga/gulma dan aturan campuran perlu diuji pada percontohan. Kategori campuran dan tidak pasti tetap dicatat. Pemeriksaan Cirata juga menemukan pola panel persegi besar yang perlu dicocokkan dengan rujukan panel surya terapung; jangan otomatis memberinya label keramba. Pembentukan batas ini diselesaikan pada tahap data dan label.

Untuk GLCM, setiap piksel lingkungan harus memiliki band sumber valid menurut mode yang digunakan dan berada dalam domain yang ditetapkan. Mode diagnostik dapat mempertahankan flag gangguan dalam lingkungan, dengan jumlah/fraksi piksel berflag dilaporkan. Lingkungan yang melewati nodata atau mask yang tetap dikeluarkan tidak diisi dengan nilai buatan. Jangan mengisi awan/nodata dengan nol saat menghitung tekstur. Untuk uji B vs. C, gunakan irisan sampel valid B/C dan laporkan kehilangan cakupan akibat jendela. Validitas A tidak menentukan sampel eksperimen B/C. Jika A dibandingkan, bentuk dan laporkan irisan valid yang sesuai pada eksperimen biner tersebut.

Mask SCL bukan jaminan bahwa seluruh awan tipis, glint dan bayangan telah hilang. Tahap seleksi mencakup pemeriksaan visual sebelum hasil metode tersedia. Mask tidak disunting untuk menghilangkan prediksi yang salah.

## 10. Isi ekspor dan metadata

Untuk skema kandidat berbasis SR, tahap 4 menyiapkan data sumber enam band Float32, SCL, mask ketat, mask diagnostik dan flag gangguan pada grid sama, serta metadata per akuisisi. Simpan SCL dan data pra-mask agar sampel diagnostik tidak hilang permanen. Kebutuhan tambahan ditetapkan setelah metode koreksi dipilih, sebelum ekspor final. Indeks boleh dihitung setelah ekspor menggunakan rumus di sini agar skala serta urutannya dapat diperiksa.

Metadata wajib mencatat ID produk, waktu akuisisi UTC, nama waduk, sensor/SPACECRAFT_NAME, processing baseline, band dan urutan, scale_applied=true, faktor konversi, CRS, affine transform, ukuran piksel, ukuran raster, nodata, interpolasi, mask/buffer, batas area dan grid acuan. Jika satu akuisisi melibatkan beberapa granula, dokumentasikan semua ID dan aturan penyusunan mosaik sebelum ekspor. Jangan menggabungkan akuisisi berbeda menjadi satu tanggal.

Sediakan RGB B4/B3/B2 dan false-color B8/B4/B3 hanya sebagai tampilan pemeriksaan. Tampilan harus mencatat band dan rentang visualisasi. Fitur model memakai reflektansi, sehingga perubahan kontras tampilan tidak mengubah angka masukan.

## 11. Pemeriksaan sebelum dipakai pada data nyata

Pemeriksaan aritmetika sintetis dilakukan pada 5 November 2026. Hasilnya menguji rumus proyek dan tidak memvalidasi kemampuan mendeteksi tutupan di waduk.

| Uji | Hasil yang diharapkan |
|---|---|
| Semua band 0,1 | NDVI = 0 dan FAI = 0 |
| r4 = 0,02, r8 = 0,30, r11 = 0,10 | NDVI = 0,875 dan FAI sekitar 0,265608466 |
| Band dikalikan 10000 | NDVI sama, FAI menjadi 10000 kali |
| r4 + r8 = 0 | NDVI tidak valid |
| NDVI = 0 dan kedua aturan lain false | A-Gambar false dan A-Teks true, hanya pada pemeriksaan logika dengan q sintetis |

Pemeriksaan saat dataset tersedia mencakup kesamaan CRS/transform, urutan band, satu kali skala, nodata, kelas kategori tetap bulat, kecocokan ROI, perhitungan indeks manual di contoh piksel, distribusi fitur, serta cakupan sebelum dan sesudah mask. A menunggu definisi q sebelum diuji pada citra.

## 12. Sumber, batas verifikasi, dan syarat menyelesaikan tahap 2

- [S1] Pu dkk. (2022), PDF lokal, halaman 3-5, 10-11 dan 14-17. [PDF](reference/Utama/remotesensing-14-01988%20%281%29.pdf)
- [S2] USGS, definisi NDVI. [Dokumentasi](https://www.usgs.gov/landsat-missions/landsat-normalized-difference-vegetation-index)
- [S3] Hu (2009), paper asli, Persamaan 4 dan pembahasan pemetaan sensor. [PDF paper](https://forum.step.esa.int/uploads/short-url/eD3ChEAaUnnChrB77a739NMAhaR.pdf)
- [S4] GEE, S2_SR_HARMONIZED, skala dan tabel band/SCL. [Katalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [S5] GEE, resampling dan agregasi. [Panduan](https://developers.google.com/earth-engine/guides/resample)
- [S6] GEE, penguncian grid ekspor dengan CRS/transform. [Panduan](https://developers.google.com/earth-engine/guides/exporting_images)
- [S7] GEE, perilaku normalizedDifference. [API](https://developers.google.com/earth-engine/apidocs/ee-image-normalizeddifference)
- [S8] Oyama dkk. (2015), DOI 10.1016/j.rse.2014.04.031. Halaman terindeks primer memuat abstrak dan penjelasan NIR/SWIR. Teks lengkap tidak berhasil dibuka melalui alat penelusuran. [Artikel](https://www.sciencedirect.com/science/article/pii/S0034425714002302)
- [S9] Halaman lampiran Pu /s1 dan percobaan tautan aset penerbit belum dapat diakses. Percobaan bukan bukti bahwa lampiran tidak ada. [Tautan yang dicantumkan paper](https://www.mdpi.com/article/10.3390/rs14091988/s1)

Syarat menyelesaikan tahap 2 adalah memastikan spesifikasi masukan empat kelas, rancangan mask serta pengolahan gangguan dan fitur yang akan diuji. Calon spesifikasi B/C dapat mendukung percontohan data. Definisi q diperlukan jika eksperimen A dilaksanakan dan tidak menjadi penghalang eksperimen empat kelas B/C yang mandiri. Periksa kebutuhan band metode koreksi yang terpilih sebelum ekspor final.
