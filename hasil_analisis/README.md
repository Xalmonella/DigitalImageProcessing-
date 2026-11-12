# Panduan Struktur Folder Hasil Analisis PCD

Folder ini disusun secara terpisah dan sistematis untuk membedakan antara **tahap percontohan awal (arsip lama 2026)** dengan **tahap penelitian utama (data baru 2025)**:

```
hasil_analisis/
│
├── 01_percontohan_awal_cirata_2026/   <--- TAHAP LAMA (Uji Coba Percontohan Awal)
│   ├── cirata_20260622_lembar_review_jernih.png   (Lembar visual review 16 petak 50x50 m)
│   ├── cirata_20260622_petak_review.geojson       (Data poligon konsensus 16 petak)
│   └── reference_observations.json                (Catatan rekonsiliasi kesepakatan dua penilai)
│
└── 02_penelitian_utama_cirata_2025/  <--- TAHAP BARU (Dataset & Penelitian Utama)
    │
    ├── water_mask/                    (Langkah 1: Pemotongan Daratan / Masking Air Waduk)
    │   ├── cirata_20250505_water_mask.tif         (GeoTIFF ilmiah cermin air waduk)
    │   └── cirata_20250505_water_mask_tampilan.png (Tampilan PNG biner badan air)
    │
    ├── dataset_sampel_32petak/        (Langkah 2: Dataset Ground Truth 32 Blok Spasial)
    │   ├── cirata_20250505_peta_sebaran_32sampel.png (Peta makro lokasi 32 kotak di waduk)
    │   ├── cirata_20250505_lembar_inspeksi_sampel.png (Kartu zoom-in detail 32 petak 10x10)
    │   └── cirata_20250505_petak_kandidat.geojson (Koordinat poligon resmi 32 sampel)
    │
    ├── klasifikasi_dan_peta/          (Langkah 3: Peta Tematik Hasil Klasifikasi Model B & C)
    │   └── [Akan diisi peta spasial 4 warna tutupan waduk]
    │
    └── laporan_evaluasi/              (Langkah 4: Rekapitulasi Metrik Akurasi & Luas Hektar)
        └── [Akan diisi tabel akurasi Precision, Recall, F1, & Luas Ha]
```

