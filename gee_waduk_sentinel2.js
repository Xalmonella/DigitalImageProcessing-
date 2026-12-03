/**
 * Skrip Google Earth Engine (GEE) - Pengambilan Citra Sentinel-2 L2A Waduk Indonesia
 * Tugas Besar Pengolahan Citra Digital (PCD)
 *
 * Kelas target:
 *   0 = Air Bersih
 *   1 = Air Keruh
 *   2 = Alga/Gulma
 *   3 = Keramba (KJA)
 *
 * Keluaran: GeoTIFF 7-band [B2, B3, B4, B8, B11, B12, SCL] pada grid 10 m
 * dalam satuan Surface Reflectance (DN * 0.0001).
 */

var WADUK = {
  'Cirata': {
    roi: ee.Geometry.Rectangle([107.239, -6.831, 107.381, -6.679]),
    tanggal: '2025-05-05'
  },
  'Saguling': {
    roi: ee.Geometry.Rectangle([107.329, -6.988, 107.532, -6.858]),
    tanggal: '2025-07-24'
  },
  'Jatiluhur': {
    roi: ee.Geometry.Rectangle([107.278, -6.676, 107.461, -6.479]),
    tanggal: '2025-09-05'
  }
};

// Pilih waduk aktif: 'Cirata', 'Saguling', atau 'Jatiluhur'
var NAMA_AKTIF = 'Cirata';
var cfg = WADUK[NAMA_AKTIF];

var startDate = ee.Date(cfg.tanggal);
var endDate = startDate.advance(1, 'day');

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(cfg.roi)
  .filterDate(startDate, endDate)
  .first();

var b8Proj = s2.select('B8').projection();

// Konversi DN ke Surface Reflectance (0-1) pada resolusi 10 m
var sr10m = s2.select(['B2', 'B3', 'B4', 'B8']).multiply(0.0001).toFloat();
var sr20m = s2.select(['B11', 'B12']).multiply(0.0001).toFloat()
              .resample('bilinear').reproject({crs: b8Proj});
var scl10m = s2.select('SCL').toFloat().reproject({crs: b8Proj});

var stack7Band = sr10m.addBands(sr20m).addBands(scl10m).clip(cfg.roi);

// Tampilkan 3 komposit pada peta GEE untuk inspeksi visual & digitasi poligon
Map.centerObject(cfg.roi, 12);
Map.addLayer(stack7Band, {bands: ['B4', 'B3', 'B2'], min: 0.0, max: 0.18, gamma: 1.4}, 'RGB True Color');
Map.addLayer(stack7Band, {bands: ['B8', 'B4', 'B3'], min: 0.0, max: 0.35}, 'False Color NIR (Alga = Merah)', false);
Map.addLayer(stack7Band, {bands: ['B12', 'B11', 'B4'], min: 0.0, max: 0.25}, 'SWIR (Air = Gelap)', false);

// Ekspor stack 7-band GeoTIFF ke Google Drive untuk diproses oleh src/prediksi_waduk.py
Export.image.toDrive({
  image: stack7Band.unmask(-9999),
  description: NAMA_AKTIF.toLowerCase() + '_' + cfg.tanggal.replace(/-/g, '') + '_multiband',
  folder: 'Tubes_PCD_Waduk',
  region: cfg.roi,
  scale: 10,
  crs: 'EPSG:32748',
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});
