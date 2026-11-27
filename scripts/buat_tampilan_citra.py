"""Bangun ulang PNG RGB, NIR false color dan SWIR dari stack terkalibrasi."""
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
from scripts.olah_pra_tubes import ROOT, STATE, stretch


def export_viewable_pngs(tif_path):
    path = Path(tif_path)
    prefix = path.name.removesuffix('_multiband.tif')
    with rasterio.open(path) as src:
        if src.tags().get('pcd_reflectance_state') != STATE:
            raise RuntimeError('Perbaiki reflektansi dengan pipeline pra-tubes terlebih dahulu.')
        data = src.read()
        valid = np.all(np.isfinite(data[:6]) & (data[:6] != src.nodata), axis=0)
    out = ROOT / 'hasil/tampilan_citra'
    out.mkdir(parents=True, exist_ok=True)
    for name, bands in [('rgb', [2, 1, 0]), ('falsecolor', [3, 2, 1]), ('swir', [5, 4, 2])]:
        Image.fromarray(stretch(data[bands], valid)).save(out / f'{prefix}_{name}_tampilan.png')
    print('Tampilan diperbarui', prefix)


if __name__ == '__main__':
    for path in sorted((ROOT / 'dataset/citra_satelit').glob('*_multiband.tif')):
        export_viewable_pngs(path)
