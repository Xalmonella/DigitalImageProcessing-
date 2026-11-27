/**
 * ============================================================================
 * SKRIP GOOGLE EARTH ENGINE (GEE) — SESUAI PROTOKOL v2.8 & SPESIFIKASI v1.9
 * Tugas Besar Pengolahan Citra Digital (PCD)
 *
 * Target 4 Kelas:
 *   0 = Air relatif jernih
 *   1 = Air keruh
 *   2 = Alga/gulma (tutupan terapung)
 *   3 = Keramba (KJA - kelas pembeda untuk menekan positif palsu alga/gulma)
 *
 * Kandidat Pasangan Citra Sentinel-2 & Rujukan Google Earth Tahun 2025:
 *   - Cirata    : S2 2025-05-05 atau 2025-05-08 (Rujukan GE: 14 Mei 2025)
 *   - Saguling  : S2 2025-07-24                 (Rujukan GE: 25 Juli 2025)
 *   - Jatiluhur : S2 2025-09-05                 (Rujukan GE: 5 September 2025)
 *
 * Ketentuan Spesifikasi Tahap 2 v1.9 yang Diterapkan:
 *   1. Produk: COPERNICUS/S2_SR_HARMONIZED, konversi SR = DN * 0.0001 (sekali).
 *   2. Enam band SR: B2, B3, B4, B8 (10 m asli) + B11, B12 (20 m -> 10 m bilinear).
 *   3. Band kualitas: SCL (20 m -> 10 m nearest-neighbor).
 *   4. Mengekspor data PRA-MASK (dengan nodata = -9999) beserta band SCL,
 *      flag Mode Ketat, dan flag Mode Diagnostik agar bayangan/cirrus (SCL 3/10)
 *      dan buffer 20 m tidak hilang permanen.
 *   5. ROI diperluas untuk memuat poligon peta dan konteks minimal 100 m.
 * ============================================================================
 */

// ----------------------------------------------------------------------------
// 1. PILIH WADUK & TANGGAL KANDIDAT UTAMA 2025
// ----------------------------------------------------------------------------
var CANDIDATES_2025 = {
  'Cirata': {
    roi: ee.Geometry.Rectangle([107.2389779701088, -6.830708902817259, 107.38080098628394, -6.679365304560519]),
    targetDate: '2025-05-05', // Alternatif: '2025-05-08' (GE rujukan: 2025-05-14)
    geRefDate: '2025-05-14'
  },
  'Saguling': {
    roi: ee.Geometry.Rectangle([107.32939854786936, -6.9883810839589575, 107.53239043333006, -6.858504451589584]),
    targetDate: '2025-07-24', // GE rujukan: 2025-07-25
    geRefDate: '2025-07-25'
  },
  'Jatiluhur': {
    roi: ee.Geometry.Rectangle([107.2780577625735, -6.675879320682946, 107.46103923983478, -6.479323788199829]),
    targetDate: '2025-09-05', // GE rujukan: 2025-09-05
    geRefDate: '2025-09-05'
  }
};

// Ubah nama waduk aktif di sini: 'Cirata', 'Saguling', atau 'Jatiluhur'
var ACTIVE_RESERVOIR = 'Cirata';
var cfg = CANDIDATES_2025[ACTIVE_RESERVOIR];

// ROI mencakup poligon peta dan konteks minimal 100 m; diperbarui 13 November 2026.
var roiBuffered = cfg.roi; // ROI sudah diperluas dan memuat konteks batas OSM.

// ----------------------------------------------------------------------------
// 2. AMBIL CITRA SENTINEL-2 PER TANGGAL AKUISISI
// ----------------------------------------------------------------------------
var startDate = ee.Date(cfg.targetDate);
var endDate   = startDate.advance(1, 'day');

var s2Col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(roiBuffered)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.eq('MGRS_TILE', '48MYT'));

print('=== WADUK:', ACTIVE_RESERVOIR, '| Tanggal Target:', cfg.targetDate, '===');
print('Tanggal slider Google Earth, bukan tanggal akuisisi label terverifikasi:', cfg.geRefDate);
print('Granula ditemukan pada tanggal target:', s2Col);

var rawImg = ee.Image(s2Col.first());

// Ambil informasi CRS dan transform asli dari band B8 (10 m) sebagai grid acuan
var b8Proj = rawImg.select('B8').projection();
print('Grid Acuan B8 (CRS & Transform):', b8Proj);

// ----------------------------------------------------------------------------
// 3. KONVERSI SKALA SR (0.0001) & PENYELARASAN GRID 10 M (BILINEAR VS NEAREST)
// ----------------------------------------------------------------------------
// Band 10 m asli: B2, B3, B4, B8 -> dikali 0.0001 (Float32)
var sr10m = rawImg.select(['B2', 'B3', 'B4', 'B8'])
                  .multiply(0.0001)
                  .toFloat();

// Band 20 m: B11, B12 -> dikali 0.0001, lalu interpolasi bilinear ke grid 10 m B8
var sr20m_bilinear = rawImg.select(['B11', 'B12'])
                           .multiply(0.0001)
                           .toFloat()
                           .resample('bilinear')
                           .reproject({crs: b8Proj});

// Band SCL (kategori kualitas): dipertahankan nearest-neighbor pada grid 10 m B8
var scl10m = rawImg.select('SCL')
                   .toFloat()
                   .reproject({crs: b8Proj});

// ----------------------------------------------------------------------------
// 4. PEMBENTUKAN MASK MODE KETAT & MODE DIAGNOSTIK (SPESIFIKASI BAGIAN 9)
// ----------------------------------------------------------------------------
// Kelas SCL yang memicu buffer 20 m pada Mode Ketat: 3 (Shadow), 8 (Cloud med), 9 (Cloud high), 10 (Cirrus)
var sclCloudOrShadow = scl10m.eq(3).or(scl10m.eq(8)).or(scl10m.eq(9)).or(scl10m.eq(10));
var buffer20mFlag = sclCloudOrShadow.focal_max(20, 'circle', 'meters').rename('FLAG_BUFFER_20M');

// Mode Ketat: kecualikan SCL 0, 1, 3, 8, 9, 10, 11 serta buffer 20 m dari SCL 3/8/9/10
var invalidStrict = scl10m.eq(0).or(scl10m.eq(1)).or(scl10m.eq(3))
                          .or(scl10m.eq(8)).or(scl10m.eq(9)).or(scl10m.eq(10))
                          .or(scl10m.eq(11)).or(buffer20mFlag.eq(1));
var validStrictMask = invalidStrict.not().toFloat().rename('VALID_STRICT');

// Mode Diagnostik: kecualikan SCL 0, 1, 8, 9, 11; pertahankan SCL 3 & 10 serta buffer sebagai flag
var invalidDiag = scl10m.eq(0).or(scl10m.eq(1)).or(scl10m.eq(8))
                        .or(scl10m.eq(9)).or(scl10m.eq(11));
var validDiagMask = invalidDiag.not().toFloat().rename('VALID_DIAG');

// ----------------------------------------------------------------------------
// 5. PERHITUNGAN PRATINJAU NDVI & FAI (SPESIFIKASI BAGIAN 6)
// ----------------------------------------------------------------------------
// Rumus FAI dengan panjang gelombang nominal tetap: B4=665 nm, B8=835 nm, B11=1610 nm
// k = (835 - 665) / (1610 - 665) = 170 / 945
var r4  = sr10m.select('B4');
var r8  = sr10m.select('B8');
var r11 = sr20m_bilinear.select('B11');

var denomNdvi = r8.add(r4);
var validNdviDenom = denomNdvi.abs().gt(0.000001);
var ndvi = r8.subtract(r4).divide(denomNdvi).updateMask(validNdviDenom).rename('NDVI_B8_B4');

var kFai = (835.0 - 665.0) / (1610.0 - 665.0);
var baseline = r4.add(r11.subtract(r4).multiply(kFai));
var fai = r8.subtract(baseline).rename('FAI_B8_B4_B11');

// ----------------------------------------------------------------------------
// 6. TAMPILAN PEMERIKSAAN VISUAL (MATIKAN INDEKS SAAT MELABELI SAMPEL!)
// ----------------------------------------------------------------------------
Map.centerObject(cfg.roi, 13);
Map.addLayer(sr10m.clip(roiBuffered), {bands: ['B4', 'B3', 'B2'], min: 0.01, max: 0.20},
             ACTIVE_RESERVOIR + ' - True Color (B4/B3/B2)');
Map.addLayer(sr10m.clip(roiBuffered), {bands: ['B8', 'B4', 'B3'], min: 0.01, max: 0.35},
             ACTIVE_RESERVOIR + ' - False Color (B8/B4/B3)', false);
Map.addLayer(scl10m.clip(roiBuffered), {min: 0, max: 11}, 'SCL (Kelas Kualitas)', false);
Map.addLayer(validStrictMask.clip(roiBuffered), {min: 0, max: 1, palette: ['red', '00ff00']},
             'Mask Mode Ketat (Hijau = Valid)', false);
Map.addLayer(ndvi.clip(roiBuffered), {min: -0.3, max: 0.6, palette: ['blue', 'white', 'green']},
             'Pratinjau NDVI (Matikan saat melabeli!)', false);
Map.addLayer(fai.clip(roiBuffered), {min: -0.02, max: 0.05, palette: ['blue', 'white', 'red']},
             'Pratinjau FAI (Matikan saat melabeli!)', false);

// ----------------------------------------------------------------------------
// 7. EKSPOR PAKET PRA-MASK + SCL + FLAG MODE KETAT/DIAGNOSTIK KE GOOGLE DRIVE
// ----------------------------------------------------------------------------
// Urutan 10 band pada GeoTIFF ekspor:
// [0:B2, 1:B3, 2:B4, 3:B8, 4:B11, 5:B12, 6:SCL, 7:VALID_STRICT, 8:VALID_DIAG, 9:FLAG_BUFFER_20M]
// Nilai nodata diisi -9999 sesuai Spesifikasi Tahap 2 Bagian 4.
var exportStack = ee.Image.cat([
  sr10m,
  sr20m_bilinear,
  scl10m.rename('SCL'),
  validStrictMask,
  validDiagMask,
  buffer20mFlag.toFloat()
]).unmask(-9999).toFloat().clip(roiBuffered);

Export.image.toDrive({
  image: exportStack,
  description: 'S2_PreMask_' + ACTIVE_RESERVOIR + '_' + cfg.targetDate.replace(/-/g, ''),
  folder: 'TUBES_PCD_2025',
  fileNamePrefix: 'S2_PreMask_' + ACTIVE_RESERVOIR + '_' + cfg.targetDate.replace(/-/g, ''),
  region: roiBuffered,
  scale: 10,
  crs: 'EPSG:32748',
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF',
  formatOptions: {
    noData: -9999
  }
});
