import sys
sys.path.insert(0, '.')
from scripts.unduh_cirata_2025 import build_reservoir_stack
from scripts.domain_waduk import candidate_crop_bbox

if __name__ == '__main__':
    # Membangun stack ilmiah untuk Cirata 2026-06-22 (sesuai 16 petak percontohan)
    build_reservoir_stack('Cirata', candidate_crop_bbox('Cirata'), '2026-06-22', 'dataset/citra_satelit/cirata_20260622_multiband.tif')
