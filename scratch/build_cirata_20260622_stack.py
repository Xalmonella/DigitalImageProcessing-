import sys
sys.path.insert(0, '.')
from scratch.test_build_stack import build_reservoir_stack

if __name__ == '__main__':
    # Membangun stack ilmiah untuk Cirata 2026-06-22 (sesuai 16 petak percontohan)
    build_reservoir_stack('Cirata', [107.25, -6.83, 107.38, -6.68], '2026-06-22', 'data/scientific_rasters/cirata_20260622_sr_stack.tif')
