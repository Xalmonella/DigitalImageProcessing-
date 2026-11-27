"""Unduh dua waduk dengan pembentuk stack dan aturan kalibrasi yang sama."""
from scripts.unduh_cirata_2025 import build_reservoir_stack
from scripts.domain_waduk import candidate_crop_bbox

if __name__ == '__main__':
    build_reservoir_stack('Saguling', candidate_crop_bbox('Saguling'),
                          '2025-07-24', 'dataset/citra_satelit/saguling_20250724_multiband.tif')
    build_reservoir_stack('Jatiluhur', candidate_crop_bbox('Jatiluhur'),
                          '2025-09-05', 'dataset/citra_satelit/jatiluhur_20250905_multiband.tif')
