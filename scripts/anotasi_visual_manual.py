"""Gambar ulang anotasi yang didigitasi manual dari RGB/NIR/SWIR Cirata 2025.

Koordinat di ANNOTATIONS merupakan keputusan peninjau visual AI, bukan hasil
threshold atau prediksi. Skrip hanya merasterisasi dan menggambar keputusan
tersebut. Review pengguna dan peninjauan ulang disimpan terpisah; dataset/model
aktif tidak diubah oleh skrip ini.
"""
import hashlib
import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_geom
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
from PIL import Image, ImageDraw

from scripts.olah_pra_tubes import ROOT, font, save_json, stretch, write_raster

PREFIX = 'cirata_20250505'
DEST = ROOT / 'hasil/review_tubes'
LABEL_PATH = ROOT / f'dataset/label_sampel/{PREFIX}_anotasi_manual.geojson'
SOURCE_PATH = ROOT / f'dataset/citra_satelit/{PREFIX}_multiband.tif'
NAMES = {0:'Air jernih optik', 1:'Air keruh',
         2:'Alga/gulma', 3:'Keramba', 99:'Belum pasti / objek di luar 4 kelas'}
DISPLAY_NAMES = {**NAMES, 1:'Air pucat: keruh atau dasar dangkal belum terpisah', 99:'PLTS: objek di luar 4 kelas'}
COLORS = {0:(30,95,190), 1:(190,140,60), 2:(45,180,70),
          3:(185,65,175), 99:(170,170,170)}
REANALYSIS_DATE = '2026-11-20'
USER_FEEDBACK = ('untuk M09 itu adalah keramba sisanya buat konfirmasi kecuali M03 dan M04 karena saya belum mengetahui itu apa, '
                 'karena bisa saja itu air yang dangkal dan bawahnya berwarna putih atau hijau jadi gambarnya seperti itu. '
                 'coba anda cari dan konfirmasi lagi terkait M03 dan M04 atau air keruh')
WATER_REFERENCES = [
    {'title':'USGS / Kim dkk. (2024), Physics-based satellite-derived bathymetry',
     'url':'https://www.usgs.gov/publications/physics-based-satellite-derived-bathymetry-sdb-using-landsat-oli-images',
     'finding':'Sinyal optik air dangkal bergantung pada sifat optik air, pantulan dasar dan kedalaman.',
     'limit':'Dasar metode; bukan pengukuran kedalaman/kekeruhan pada M03 atau M04.'},
    {'title':'Wijayanti dkk. (2025), Bathymetry Mapping and Simulation of Water Level in Cirata Reservoir Using Dual Beam Sonar',
     'url':'https://doi.org/10.29303/jppipa.v11i2.10167',
     'local_file':'reference/cirata_batimetri_2025.pdf',
     'sha256':'1cc48f98825317f2e032715b34caddabf07b6ac42fe6e9d56b40a57454c6806d',
     'finding':'22 titik sonar, kedalaman 2,1-45,9 m; metode kriging. Tabel 1 / halaman PDF 5 dan peta titik halaman PDF 3 diperiksa.',
     'limit':'M03/M04 berada di selatan rentang lintang titik ukur. Tanggal ukur yang sesuai citra 5 Mei 2025 tidak tersedia; tahun terbit bukan tanggal ukur. Tanda bujur titik 5-22 tercetak negatif dan tidak dikoreksi diam-diam.'},
]
REANALYSIS_REFERENCES = [
    {'title':'ESDM, siaran pers 12 September 2024',
     'url':'https://www.esdm.go.id/id/media-center/arsip-berita/gaungkan-transisi-energi-kementerian-esdm-gelar-forum-bersama-humas-pemerintah',
     'checked_date':REANALYSIS_DATE,'finding':'PLTS Terapung Cirata terdiri dari 13 pulau panel.',
     'limit':'Mendukung identitas konfigurasi fasilitas; bukan footprint resmi atau label tiap piksel.'},
    {'title':'Masdar, peresmian PLTS Cirata 9 November 2023',
     'url':'https://masdar.ae/en/news/newsroom/president-of-indonesia-inaugurates-',
     'checked_date':REANALYSIS_DATE,'finding':'Fasilitas PLTS terapung di Cirata telah diresmikan sebelum citra 5 Mei 2025.',
     'limit':'Tidak menyediakan label piksel atau tanggal foto referensi yang sama dengan citra.'},
    {'title':'ESA GDA, contoh morfologi keramba Cirata',
     'url':'https://gda.esa.int/story/understanding-the-planning-challenges-for-floating-solar-pv-in-indonesia/',
     'checked_date':REANALYSIS_DATE,'finding':'Contoh keramba berupa elemen kecil berulang yang dipisahkan air dan dapat berdampingan dengan vegetasi.',
     'limit':'Contoh bentuk/konteks, bukan pengesahan kelas piksel M09; tanggal tiap foto contoh tidak tersedia.'},
]
# Manually read centers of the 13 broad units visible in the source context.
# Markers make the visual count reviewable; they are not an object detector.
PV_UNIT_CENTERS = [(1040,192),(1090,183),(1040,226),(1090,217),
                   (1040,258),(1088,250),(1036,291),(1087,283),
                   (1025,326),(1083,318),(1024,360),(1074,352),(1084,380)]
REANALYSIS_NOTES = {
    'M01':'Dipertahankan sebagai label visual air terbuka relatif jernih; respons NIR rendah dan tidak terlihat tutupan rapat pada inti.',
    'M02':'Dipertahankan sebagai label visual air terbuka relatif jernih; inti dipisahkan dari struktur dan tutupan hijau yang terlihat.',
    'M03':'Kelas keruh ditarik menjadi 99. Pada inti yang sama, B8 median berubah dari 0,0183 (2025) menjadi 0,3604 (2026), konsisten dengan respons vegetasi pada 2026. Penyebab warna pucat 2025 belum terpisah antara dasar dangkal, partikel dan faktor optik lain.',
    'M04':'Kelas keruh ditarik menjadi 99. Air pada inti yang sama lebih terang pada 2026, tetapi perubahan kedalaman/dasar dan bahan tersuspensi belum dapat dipisahkan. Tidak ada kedalaman atau kekeruhan terukur khusus poligon ini.',
    'M05':'Hamparan dan respons NIR kuat mendukung tutupan vegetasi; jenis dan kemurnian tiap piksel tidak ditetapkan.',
    'M06':'Hamparan hijau di antara struktur didukung respons NIR kuat; batas terhadap keramba tetap usulan visual.',
    'M07':'Jejak sempit berada pada susunan keramba; diterima sebagai label visual berdasarkan konfirmasi pengguna. Tiap piksel tidak diklaim seluruhnya struktur.',
    'M08':'Elemen kecil searah mendukung struktur keramba; label visual diterima berdasarkan konfirmasi pengguna. Detail lebih terbatas daripada hamparan vegetasi besar.',
    'M09':'Pengguna menegaskan M09 sebagai keramba. Diterima sebagai kelas operasional area keramba (3); variasi NIR dan kemungkinan vegetasi/air di dalam piksel tetap dicatat sebagai campuran penutup, bukan alasan membatalkan identitas keramba.',
    'M10':'Identitas PLTS terapung dikonfirmasi pengguna dan didukung 13 bidang besar homogen serta konteks resmi. Tetap 99 sebagai objek di luar empat kelas.',
}
LABEL_REVISIONS = {
    'M03':{'date':REANALYSIS_DATE,'previous_class_id':1,'new_class_id':99,
           'reason':'Pengguna belum memastikan. Pembandingan tanggal dan batimetri tidak memisahkan kekeruhan dari pengaruh dasar dangkal; kelas keruh ditarik.'},
    'M04':{'date':REANALYSIS_DATE,'previous_class_id':1,'new_class_id':99,
           'reason':'Pengguna belum memastikan. Warna pucat saja tidak membuktikan kekeruhan; dasar dangkal belum tersingkirkan.'},
    'M09':{'date':REANALYSIS_DATE,'previous_class_id':99,'new_class_id':3,
           'reason':'Penegasan pengguna dan konteks sumber mendukung area keramba; kelas operasional diterima dengan catatan campuran penutup piksel.'},
}
MANUAL_REVISIONS = {'M03': {
    'date':'2026-11-20',
    'previous_vertices_col_row':[[(179,1184),(193,1181),(200,1187),(196,1199),(183,1202),(177,1194)]],
    'previous_pixel_count':347,
    'reason':'Poligon lama mencakup bercak NIR kuat/vegetasi pada bagian atas-kanan. Batas baru dipilih dari tampilan sumber untuk mengisolasi air yang lebih seragam; bukan hasil threshold otomatis.'}}

# Vertices are [column, row] at source pixel edges. Manual review used the
# source-only inspection sheets, without index values or prediction overlays.
# Earlier labels/maps have been seen in the conversation: this is not blind.
ANNOTATIONS = [
    dict(id='M01', label=0, center=(210,421), confidence='sedang',
         rings=[[(209,415),(220,414),(222,422),(220,432),(210,431),(208,424)]],
         fact='Permukaan gelap relatif seragam di antara titik/struktur kecil; inti dipilih menjauhi titik terang.',
         assumption='Inti ini ditafsirkan sebagai air terbuka relatif jernih secara optik.',
         verify='Kejernihan relatif masih interpretasi visual; warna gelap tidak mengukur kekeruhan atau mutu air.'),
    dict(id='M02', label=0, center=(718,585), confidence='sedang',
         rings=[[(710,576),(720,578),(728,585),(728,592),(720,595),(709,591),(707,583)]],
         fact='Inti perairan gelap tanpa hamparan hijau jelas, di antara deretan struktur dan bercak hijau; inti dipilih menjauhi keduanya.',
         assumption='Area inti merupakan air terbuka relatif jernih secara optik.',
         verify='Periksa struktur/tutupan kecil yang tidak terpisahkan dan kejernihan relatif; tidak menyatakan air aman atau bebas alga mikroskopis.'),
    dict(id='M03', label=99, display_group=1, center=(188,1189), confidence='belum pasti: keruh atau pengaruh dasar',
         rings=[[(182,1190),(190,1190),(194,1195),(191,1199),(184,1200),(180,1196)]],
         fact='Inti revisi berada pada air pucat di alur masuk; batas lama yang mencakup bercak NIR kuat di atas-kanan sudah dikeluarkan.',
         assumption='Bahan tersuspensi maupun dasar dangkal berwarna terang/hijau dapat memengaruhi penampakan; keduanya dapat terjadi bersamaan.',
         verify='Belum dapat mengonfirmasi keruh ataupun dasar dangkal. Perlu bukti yang membedakan dasar/kedalaman dan kondisi air pada lokasi serta waktu ini; tidak digunakan sebagai label keruh.'),
    dict(id='M04', label=99, display_group=1, center=(208,1126), confidence='belum pasti: keruh atau pengaruh dasar',
         rings=[[(202,1123),(214,1123),(219,1128),(211,1133),(201,1130)]],
         fact='Ada pita air lebih pucat di dalam perairan gelap, dengan tepi darat di sisi kanan konteks.',
         assumption='Variasi kekeruhan maupun pengaruh dasar dangkal mungkin menghasilkan pita pucat; warna saja belum memisahkannya.',
         verify='Belum dapat mengonfirmasi keruh ataupun dasar dangkal. M03/M04 masih satu sistem inlet, bukan dua lokasi uji independen.'),
    dict(id='M05', label=2, center=(852,744), confidence='relatif tinggi untuk tutupan vegetasi',
         rings=[[(835,732),(850,728),(866,731),(872,741),(868,753),(856,759),(841,754),(835,744)]],
         fact='Hamparan hijau menyatu, bertekstur halus, dan memiliki respons merah/magenta kuat pada tampilan NIR; inti menjauhi celah gelap.',
         assumption='Hamparan ditafsirkan sebagai tutupan vegetasi terapung dalam kelas operasional alga/gulma.',
         verify='Periksa bahwa inti berada di perairan dan tidak memuat struktur tersembunyi; jenis gulma/alga tidak ditentukan.'),
    dict(id='M06', label=2, center=(821,556), confidence='relatif tinggi untuk tutupan vegetasi',
         rings=[[(810,548),(823,547),(835,552),(839,560),(832,568),(815,566),(807,558)]],
         fact='Hamparan hijau dengan respons magenta NIR berada di antara deretan struktur dan celah air gelap; dipilih bagian tengah hamparan.',
         assumption='Bagian tengah tersebut merupakan tutupan vegetasi terapung.',
         verify='Batas terhadap struktur dan celah air tetap perlu review; tutupan vegetasi tidak membuktikan spesies atau kemurnian setiap piksel.'),
    dict(id='M07', label=3, center=(309,414), confidence='sedang',
         rings=[[(285,408),(290,408),(300,410),(302,411),(301,412),(289,411),(285,410)],
                [(304,420),(308,420),(310,421),(309,423),(305,424),(304,423)],
                [(320,420),(324,420),(326,421),(325,423),(321,423),(320,422)]],
         fact='Beberapa elemen sempit terang berada dalam susunan berulang di atas latar air; hanya jejak elemen terpilih diberi warna.',
         assumption='Jejak struktur kecil ditafsirkan sebagai keramba, didukung keterangan pengguna tentang konteks area barat laut.',
         verify='Periksa kecocokan jejak dengan struktur. Air sela dan vegetasi pada keramba tidak otomatis berkelas keramba; piksel belum tentu murni.'),
    dict(id='M08', label=3, center=(539,539), confidence='sedang',
         rings=[[(531,530),(533,531),(535,533),(533,535),(531,533)],
                [(540,532),(543,533),(545,535),(543,536),(540,534)]],
         fact='Elemen terang memanjang mengikuti beberapa deret searah; terdapat pula titik hijau di sekitar deretan.',
         assumption='Elemen memanjang terpilih ditafsirkan sebagai bagian struktur keramba.',
         verify='Jejak tipis sensitif terhadap posisi piksel 10 m. Periksa vegetasi yang menempel; kepastian lebih rendah daripada hamparan vegetasi besar.'),
    dict(id='M09', label=3, center=(321,396), confidence='keramba dikonfirmasi pengguna; penutup piksel campuran',
         rings=[[(317,390),(325,390),(329,398),(326,403),(318,400)]],
         fact='Bercak hijau berada di dalam susunan struktur kecil; respons NIR bervariasi kuat antarpiksel dalam poligon.',
         assumption='Kelas operasional area keramba dapat mencakup struktur, air sela dan vegetasi pada resolusi sumber.',
         verify='Area diterima sebagai keramba berdasarkan konfirmasi pengguna dan konteks citra. Kemurnian material tiap piksel tidak diklaim; besar NIR tidak dijadikan threshold pembuat label.'),
    dict(id='M10', label=99, center=(1041,189), confidence='indikasi sangat kuat PLTS; objek lain',
         rings=[[(1026,183),(1056,183),(1056,195),(1026,195)]],
         fact='Konteks memperlihatkan 13 bidang besar homogen; poligon M10 mengambil inti 300 x 120 m dari salah satu bidang.',
         assumption='Bentuk, skala dan konfigurasi konsisten dengan identitas PLTS yang dikonfirmasi pengguna.',
         verify='Flag 99 berarti objek di luar empat kelas. Identitas PLTS terkonfirmasi pengguna; batas resmi operator tidak diklaim.'),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints():
    paths = sorted((ROOT/'dataset/citra_satelit').glob('*_multiband.tif'))
    paths += [ROOT/'dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson',
              ROOT/'dataset/label_sampel/cirata_20260622_label_percontohan_16petak.geojson',
              ROOT/'hasil/ml_tubes/model_eksploratif.json',
              ROOT/'hasil/ml_tubes/pembagian_spasial.json',
              ROOT/'hasil/ml_tubes/hasil_validasi_spasial.json',
              ROOT/f'hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif',
              ROOT/f'hasil/mask_waduk/{PREFIX}_mask_waduk.tif']
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in paths}


def draw_overlay(rgb, labels):
    overlay=rgb.copy()
    for key,color in COLORS.items():
        mask=labels==key
        overlay[mask]=np.round(.55*rgb[mask]+.45*np.array(color)).astype('uint8')
    return overlay


def wrapped(draw, xy, text, width=105, size=17, spacing=22):
    x,y=xy
    for line in textwrap.wrap(text,width=width):
        draw.text((x,y),line,fill='black',font=font(size));y+=spacing
    return y


def bright_source_rgb(data, valid):
    """Apply display gamma to floating-point intensities before quantization."""
    rgb=np.zeros((*valid.shape,3),dtype='uint8')
    for i,b in enumerate([2,1,0]):
        low,high=np.percentile(data[b,valid],[1.5,98.5])
        normalized=np.clip((data[b]-low)/max(high-low,1e-6),0,1)
        rgb[...,i]=np.where(valid,np.round(255*np.sqrt(np.nan_to_num(normalized))),0).astype('uint8')
    return rgb


def reconcile_latest_feedback(props):
    """Apply this explicit user review once, retaining the previous statements."""
    pid=props['annotation_id']
    if pid not in {'M03','M04','M05','M06','M07','M08','M09'}:
        return
    previous=props.get('user_review') or {}
    if previous.get('statement')==USER_FEEDBACK:
        return
    history=previous.get('history',[])[:]
    if previous:
        history.append({k:v for k,v in previous.items() if k!='history'})
    accepted=pid not in {'M03','M04'}
    review={'date':REANALYSIS_DATE,'source':'direct_user_feedback',
            'statement':USER_FEEDBACK,'history':history,
            'mapping_basis':'M09 disebut eksplisit; sisanya dikonfirmasi dengan pengecualian eksplisit M03/M04.',
            'is_class_confirmation':accepted,'is_boundary_confirmation':False,
            'confirmed_class_id':props['proposed_class_id'] if accepted else None,
            'confirmation_scope':'shown_annotation_areas_operational_visual_class' if accepted else 'unresolved_pale_water_cause'}
    if accepted:
        review['summary']='Pengguna mengonfirmasi '+NAMES[props['proposed_class_id']].lower()+' pada area ini.'
        props['status']='user_confirmed_visual_label'
    else:
        review['summary']='Belum dikonfirmasi; pengguna mengusulkan kemungkinan dasar dangkal putih/hijau.'
        props['status']='unresolved_turbidity_vs_bottom_effect_excluded_99'
    if pid=='M09':
        review['reconciliation_reason']=LABEL_REVISIONS[pid]['reason']
        review['summary']='Pengguna menegaskan M09 keramba; label area diterima, catatan campuran tetap disimpan.'
    props['user_review']=review
    props['approved_for_training']=accepted


def water_evidence(data, profile, features):
    """Compare identical manually selected pixels; do not infer depth or NTU."""
    other_prefix='cirata_20260622'
    other_path=ROOT/f'dataset/citra_satelit/{other_prefix}_multiband.tif'
    with rasterio.open(other_path) as src:
        assert src.crs==profile['crs'] and src.transform==profile['transform']
        assert (src.height,src.width)==data.shape[1:]
        other=src.read()
    quality_path=ROOT/f'hasil/mask_kualitas/{other_prefix}_mask_kualitas.tif'
    with rasterio.open(quality_path) as src:
        assert src.crs==profile['crs'] and src.transform==profile['transform']
        other_quality=src.read(1).astype(bool)
    other_valid=np.all(np.isfinite(other[:6])&(other[:6]!=-9999),axis=0)
    for ref in WATER_REFERENCES:
        if ref.get('local_file'):
            assert digest(ROOT/ref['local_file'])==ref['sha256'],'Bathymetry reference changed'
    cases=[]
    for f in features:
        p=f['properties']
        if p['annotation_id'] not in {'M03','M04'}:
            continue
        geom=transform_geom('EPSG:4326',profile['crs'],f['geometry'])
        selected=rasterize([(geom,1)],out_shape=data.shape[1:],transform=profile['transform'],dtype='uint8').astype(bool)
        assert int(selected.sum())==p['pixel_count']
        usable=selected&other_quality&other_valid
        counts=Counter(int(v) for v in other[6,usable])
        stats={}
        for index,band in enumerate(['B2','B3','B4','B8','B11','B12']):
            stats[band]={'median_20250505':round(float(np.median(data[index,selected])),6),
                         'median_20260622':round(float(np.median(other[index,usable])),6) if usable.any() else None}
        centroid=shape(f['geometry']).centroid
        cases.append({'annotation_id':p['annotation_id'],'manual_pixel_count':int(selected.sum()),
                      'source_2025_quality_pass_pixels':p['strict_quality_pixel_count'],
                      'source_2026_quality_pass_pixels':int(usable.sum()),
                      'source_2026_scl_counts_on_usable_pixels':{str(k):v for k,v in sorted(counts.items())},
                      'wgs84_centroid_lon_lat':[centroid.x,centroid.y],
                      'south_of_all_reported_bathymetry_points':shape(f['geometry']).bounds[3]<-6.770611111,
                      'source_band_medians':stats,'decision_class_id':99,'accepted_for_training':False,
                      'interpretation':REANALYSIS_NOTES[p['annotation_id']]})
    rgb_high=np.array([.15,.15,.15]);nir_high=np.array([.45,.15,.15]);gamma=.65
    displays=[]
    for arr in [data,other]:
        valid=np.all(np.isfinite(arr[:6])&(arr[:6]!=-9999),axis=0)
        for bands,high in [([2,1,0],rgb_high),([3,2,1],nir_high)]:
            normalized=np.nan_to_num(arr[bands].transpose(1,2,0))/high
            display=np.round(255*np.clip(normalized,0,1)**gamma).astype('uint8')
            display[~valid]=0
            displays.append(display)
    canvas=Image.new('RGB',(1480,1220),'white');draw=ImageDraw.Draw(canvas)
    draw.text((20,14),'M03-M04 | lokasi sama, dua tanggal | skala warna tetap',font=font(28),fill='black')
    draw.text((20,56),'RGB 0-0,15; NIR/R/G 0-0,45/0,15/0,15; gamma 0,65. Warna semu bukan kelas.',font=font(18),fill='black')
    columns=['5 Mei 2025 RGB','5 Mei 2025 NIR semu','22 Juni 2026 RGB','22 Juni 2026 NIR semu']
    water_features=[f for f in features if f['properties']['annotation_id'] in {'M03','M04'}]
    for j,f in enumerate(water_features):
        p=f['properties'];cx,cy=p['context_center_col_row'];box=(cx-36,cy-36,cx+36,cy+36);y=105+j*500
        draw.text((20,y),p['annotation_id']+' | putih = poligon diperiksa; status 99 (belum pasti)',font=font(23),fill='black')
        for k,(arr,title) in enumerate(zip(displays,columns)):
            x=20+k*365;draw.text((x,y+35),title,font=font(18),fill='black')
            patch=Image.fromarray(arr).crop(box).resize((324,324),Image.Resampling.NEAREST);pd=ImageDraw.Draw(patch)
            for ring in p['vertices_col_row']:
                points=[((a-box[0])*4.5,(b-box[1])*4.5) for a,b in ring]
                pd.line(points+[points[0]],fill='white',width=2)
            canvas.paste(patch,(x,y+64))
        item=cases[j]
        wrapped(draw,(20,y+398),f"FAKTA: {item['source_2025_quality_pass_pixels']}/{item['manual_pixel_count']} piksel lolos kualitas 2025; "
                f"{item['source_2026_quality_pass_pixels']}/{item['manual_pixel_count']} lolos 2026. Lolos kualitas tidak memastikan kelas.",width=160,size=17)
        note='ASUMSI: respons 2026 konsisten dengan vegetasi; tidak menentukan penyebab warna air 2025.' if p['annotation_id']=='M03' else 'ASUMSI: pita lebih terang pada 2026; kekeruhan dan perubahan dasar/kedalaman belum dapat dipisahkan.'
        wrapped(draw,(20,y+445),note,width=160,size=17)
    draw.text((20,1120),'PERLU VERIFIKASI: pengaruh dasar/kedalaman dan sifat air pada lokasi serta tanggal yang sesuai.',font=font(18),fill='black')
    draw.text((20,1156),'Tidak dihitung kedalaman atau NTU. Kedua tanggal berbeda kondisi; label tidak dipindahkan antartanggal.',font=font(18),fill='black')
    name=f'{PREFIX}_verifikasi_air_pucat.png';canvas.save(DEST/name)
    result={'date':REANALYSIS_DATE,'method':'same_manual_pixel_footprints_two_dates_fixed_display_ranges',
            'uses_index_or_model_to_label':False,'depth_or_NTU_estimated':False,
            'image':name,'cases':cases,'references':WATER_REFERENCES,
            'bathymetry_paper':{'reported_sample_count':22,'reported_depth_range_m':[2.1,45.9],
                               'reported_latitude_range':[-6.770611111,-6.715027778],
                               'interpolation':'kriging; interpolated map is not a point measurement at M03/M04',
                               'measurement_date_matching_source':None,
                               'longitude_sign_issue':'Points 5-22 printed negative; not silently corrected or used for nearest-depth assignment'},
            'display':{'RGB_high':rgb_high.tolist(),'NIR_R_G_high':nir_high.tolist(),'gamma':gamma,'resize':'nearest'},
            'source_2025_sha256':digest(SOURCE_PATH),'source_2026_sha256':digest(other_path),
            'source_2026_quality_mask_sha256':digest(quality_path),
            'conclusion':'M03/M04 belum dapat dikonfirmasi keruh atau dangkal. Keduanya 99 dan dikeluarkan dari label pelatihan.'}
    save_json(DEST/'verifikasi_air_pucat.json',result)
    return result


def comparison_sheet(bright, features):
    props={f['properties']['annotation_id']:f['properties'] for f in features}
    pv_confirmed=(props['M10'].get('user_review') or {}).get('is_object_identity_confirmation') is True
    canvas=Image.new('RGB',(1300,1340),'white');draw=ImageDraw.Draw(canvas)
    draw.text((20,12),'PEMERIKSAAN M09 vs M10 | Cirata 5 Mei 2025',font=font(30),fill='black')
    draw.text((20,55),'RGB sumber diterangkan. Poligon kuning = lokasi anotasi; angka 1-13 = hitungan visual bidang besar.',font=font(18),fill='black')
    configs=[('M09',(171,246,471,546),(291,381,351,411)),('M10',(910,130,1210,430),(1011,174,1071,204))]
    for i,(pid,context,detail) in enumerate(configs):
        x=20+i*650;draw.text((x,99),pid+' | konteks 3 km x 3 km',font=font(23),fill='black')
        for box,yy,size in [(context,135,(600,600)),(detail,813,(600,300))]:
            tile=Image.fromarray(bright).crop(box).resize(size,Image.Resampling.NEAREST);td=ImageDraw.Draw(tile)
            for ring in props[pid]['vertices_col_row']:
                pts=[((a-box[0])*size[0]/(box[2]-box[0]),(b-box[1])*size[1]/(box[3]-box[1])) for a,b in ring]
                td.line(pts+[pts[0]],fill='yellow',width=2)
            if pid=='M10' and box==context:
                for index,(cx,cy) in enumerate(PV_UNIT_CENTERS,1):
                    xx=(cx-box[0])*2;zz=(cy-box[1])*2
                    td.ellipse((xx-11,zz-11,xx+11,zz+11),fill='white',outline='black')
                    td.text((xx-8 if index>=10 else xx-4,zz-8),str(index),fill='black',font=font(14))
            if pid=='M09' and box==detail:
                for index,(cx,cy) in enumerate([(321.5,396.5),(324.5,398.5)],1):
                    xx=(cx-box[0])*10;zz=(cy-box[1])*10
                    td.ellipse((xx-6,zz-6,xx+6,zz+6),outline='white',width=2)
                    td.text((xx+9,zz-18),f'P{index}',fill='white',font=font(16))
            length=100*size[0]/((box[2]-box[0])*10)
            td.line((15,size[1]-20,15+length,size[1]-20),fill='white',width=4)
            td.text((15,size[1]-48),'100 m',font=font(18),fill='white');canvas.paste(tile,(x,yy))
        draw.text((x,767),pid+' | detail 600 m x 300 m',font=font(23),fill='black')
    notes=['FAKTA: skala konteks sama antarkedua area; skala detail juga sama. P1/P2 adalah titik pemeriksaan, bukan label otomatis.',
           'M09: struktur kecil dengan bercak hijau; NIR bervariasi. M10: 13 bidang luas dan homogen dalam satu kompleks.',
           'STATUS: M09 dikonfirmasi sebagai keramba; identitas M10 sebagai PLTS dikonfirmasi pengguna.' if pv_confirmed else 'INFERENSI: M09 mendukung area keramba bercampur vegetasi; M10 sangat kuat mengarah pada PLTS terapung.',
           'Putusan: M09 = 3 (area keramba; penutup piksel dapat bercampur); M10 = 99 (objek lain).',
           'Sumber pendukung M10: ESDM (13 pulau PLTS Cirata) dan Masdar (fasilitas beroperasi sebelum Mei 2025).']
    for j,line in enumerate(notes):draw.text((20,1145+j*34),line,font=font(17),fill='black')
    name=f'{PREFIX}_perbandingan_M09_M10.png';canvas.save(DEST/name)
    return name


def correction_sheet(bright, nir, features):
    p=next(f['properties'] for f in features if f['properties']['annotation_id']=='M03')
    box=(165,1175,210,1210);canvas=Image.new('RGB',(1260,640),'white');draw=ImageDraw.Draw(canvas)
    draw.text((20,12),'KOREKSI POLIGON M03 | Cirata 5 Mei 2025',font=font(28),fill='black')
    draw.text((20,53),'Oranye = batas lama; putih = revisi manual. Warna di dalam citra sumber bukan label tambahan.',font=font(18),fill='black')
    for i,(name,image_array) in enumerate([('RGB sumber diperjelas',bright),('NIR false color',nir)]):
        x=20+i*630;draw.text((x,90),name,font=font(20),fill='black')
        tile=Image.fromarray(image_array).crop(box).resize((540,420),Image.Resampling.NEAREST);d=ImageDraw.Draw(tile)
        for rings,color in [(MANUAL_REVISIONS['M03']['previous_vertices_col_row'],'orange'),(p['vertices_col_row'],'white')]:
            for ring in rings:
                pts=[((a-box[0])*12,(b-box[1])*12) for a,b in ring];d.line(pts+[pts[0]],fill=color,width=3)
        canvas.paste(tile,(x,120))
    draw.text((20,560),f"FAKTA: batas lama 347 piksel; batas revisi {p['pixel_count']} piksel. Bercak NIR kuat dikeluarkan dari usulan air keruh.",font=font(18),fill='black')
    draw.text((20,598),'Status kini 99: keruh dan pengaruh dasar dangkal belum terpisah. Batas tidak dipilih dari keluaran model.',font=font(18),fill='black')
    name=f'{PREFIX}_koreksi_M03.png';canvas.save(DEST/name)
    return name


def sheets(views, mask, features, bright):
    overlay=draw_overlay(views[0],mask)
    outputs=[]
    for label in [0,1,2,3,99]:
        # Keep canonical sheet names when an unresolved water label moves to
        # 99. The display group is not a training class.
        selected=[f for f in features if f['properties']['display_group']==label]
        selected_labels={f['properties']['proposed_class_id'] for f in selected}
        selected_mask=np.where(np.isin(mask,list(selected_labels)),mask,255)
        class_overlay=draw_overlay(views[0],selected_mask)
        dark_review=label in (0,1,3,99)
        if dark_review:
            panels=[views[0],bright,views[1],draw_overlay(bright,selected_mask)]
            names=['RGB sumber','RGB diperjelas (gamma 0,5)','NIR false color','RGB jelas + anotasi manual']
        else:
            panels=[*views,class_overlay]
            names=['RGB sumber','NIR false color','SWIR false color','RGB + anotasi manual']
        height=130+len(selected)*535
        canvas=Image.new('RGB',(1460,height),'white');draw=ImageDraw.Draw(canvas)
        name=DISPLAY_NAMES[label]
        draw.text((18,14),f'ANOTASI VISUAL MANUAL | Cirata 5 Mei 2025 | {name}',font=font(24),fill='black')
        draw.text((18,55),'Anotasi AI dan review pengguna. Pembesaran nearest-neighbor tidak menambah detail sumber 10/20 m.',font=font(18),fill='black')
        if dark_review:
            draw.text((18,80),'Gamma hanya memperjelas tampilan; reflektansi GeoTIFF dan keputusan kelas tetap. Detail baru tidak ditambahkan.',font=font(16),fill='black')
        for j,f in enumerate(selected):
            p=f['properties'];cx,cy=p['context_center_col_row'];box=(cx-36,cy-36,cx+36,cy+36);y=102+j*535
            object_confirmed=(p.get('user_review') or {}).get('is_object_identity_confirmation') is True
            state='PLTS dikonfirmasi pengguna; objek lain' if object_confirmed else 'label visual dikonfirmasi pengguna' if p['approved_for_training'] else p['visual_confidence']
            draw.text((18,y),f"{p['annotation_id']} | {state} | {p['pixel_count']} piksel terpilih",font=font(21),fill='black')
            for k,(name,arr) in enumerate(zip(names,panels)):
                x=18+k*360;draw.text((x,y+35),name,font=font(18),fill='black')
                patch=Image.fromarray(arr).crop(box).resize((324,324),Image.Resampling.NEAREST)
                if k==3:
                    # Outline digitized polygons, never an object bounding box.
                    d=ImageDraw.Draw(patch)
                    for ring in p['vertices_col_row']:
                        pts=[((a-box[0])*4.5,(b-box[1])*4.5) for a,b in ring]
                        d.line(pts+[pts[0]],fill=COLORS[p['proposed_class_id']],width=3)
                canvas.paste(patch,(x,y+64))
            yy=wrapped(draw,(18,y+399),'FAKTA: '+p['fact'],width=155,size=16,spacing=21)
            note='STATUS: Identitas PLTS sudah dikonfirmasi pengguna; kode 99 digunakan untuk objek di luar empat kelas.' if object_confirmed else 'ASUMSI: '+p['assumption']
            wrapped(draw,(18,yy+3),note,width=155,size=16,spacing=21)
            if p.get('user_review'):
                wrapped(draw,(18,y+478),'REVIEW PENGGUNA: '+p['user_review']['summary'],width=155,size=16,spacing=21)
        draw.text((18,height-28),'Label hanya di dalam poligon bergaris. Warna citra di luarnya tidak menunjukkan kelas; area lain belum dilabeli.',font=font(16),fill='black')
        name=f'{PREFIX}_anotasi_manual_{label}.png';canvas.save(DEST/name);outputs.append(name)
    overview=Image.fromarray(overlay);d=ImageDraw.Draw(overview)
    for f in features:
        p=f['properties'];cx,cy=p['context_center_col_row'];color=COLORS[p['proposed_class_id']]
        label=p['annotation_id'];dx,dy=(15,-25) if label!='M09' else (15,15)
        d.line((cx,cy,cx+dx,cy+dy),fill='white',width=2)
        x,y=cx+dx,cy+dy;d.rectangle((x-2,y-2,x+43,y+20),fill='white')
        d.text((x,y),label,font=font(16),fill=color)
    frame=Image.new('RGB',(overview.width,overview.height+100),'white');frame.paste(overview,(0,100));d=ImageDraw.Draw(frame)
    d.text((16,10),'LOKASI 10 ANOTASI MANUAL | Cirata 5 Mei 2025 | anotasi dan review',fill='black',font=font(26))
    d.text((16,48),'Biru=jernih optik; hijau=alga/gulma; ungu=keramba; abu=belum pasti/objek lain. Latar belum dilabeli.',fill='black',font=font(20))
    name=f'{PREFIX}_lokasi_anotasi_manual.png';frame.save(DEST/name);outputs.append(name)
    return outputs


def write_report(features, summary, images, water):
    pv_confirmed='M10' in summary['user_confirmed_other_object_ids']
    lines=['# Anotasi visual manual Cirata 5 Mei 2025','',
           'Anotasi ini dibuat dengan memilih dan mendigitasi geometri secara visual dari citra yang sudah ada. Ini bukan keluaran ML atau aturan indeks. Skrip hanya menggambar ulang keputusan yang telah dibuat.','',
           f"**Status:** anotasi visual AI beserta review pengguna. {summary['approved_for_training_area_count']} area diterima sebagai label visual untuk penyusunan dataset; {len(summary['user_confirmed_other_object_ids'])} objek lain sudah dikonfirmasi identitasnya. Model dan dataset pelatihan aktif belum diganti.",'',
           f"**FAKTA:** {len(features)} area contoh dipilih secara purposif dari satu citra, dengan {summary['selected_pixel_count']} piksel terpilih. Ini bukan peta seluruh waduk atau sampel akurasi acak/independen. M03/M04 berasal dari sistem inlet yang sama dan belum dikonfirmasi keruh.",'',
           '**ASUMSI:** penampakan yang diuraikan per area mendukung kelas usulan. Keyakinan visual bersifat kualitatif; bukan probabilitas model atau ukuran akurasi.','',
           '**PERLU VERIFIKASI PADA BAGIAN TERBUKA:** kelas yang belum disepakati, campuran pada piksel dan konflik interpretasi objek. Kejernihan dan kekeruhan adalah tafsir optik; tidak mengukur mutu air. Kelas alga/gulma tidak menentukan spesies.','',
           f"**FAKTA REVIEW PENGGUNA:** {summary['reviewed_annotation_count']} area telah mendapat tanggapan; pengguna menyebut kelas pada {summary['class_confirmed_annotation_count']} area. Label visual diterima: {', '.join(summary['accepted_annotation_ids']) or 'belum ada'}. Identitas objek lain dikonfirmasi: {', '.join(summary['user_confirmed_other_object_ids']) or 'belum ada'}. Penilaian kelas piksel yang masih ditahan: {', '.join(summary['pending_interpretation_annotation_ids']) or 'tidak ada'}. Pernyataan identitas area dipisahkan dari keputusan kelas piksel yang dipakai.",'',
           'Lembar air dan keramba/PLTS menyediakan RGB yang diperjelas memakai gamma 0,5 untuk menanggapi gambar gelap. Kolomnya: RGB asli, RGB diperjelas, NIR, lalu RGB diperjelas dengan anotasi. Perubahan tampilan tidak mengubah reflektansi, geometri atau detail sensor. Perbandingan lintas tanggal di bawah memakai rentang tetap yang terpisah dan ditulis pada gambar.','',
           '**Cara membaca warna:** warna anotasi hanya berlaku di dalam poligon bergaris pada kolom paling kanan. Hijau pada RGB sumber merupakan warna citra, bukan label tambahan. NIR/SWIR adalah komposit warna semu. M09 beranotasi ungu sebagai keramba; M03/M04 dan M10 abu-abu karena belum pasti atau objek lain.','',
           '## Peninjauan ulang 20 November 2026','',
           'Perbandingan berikut memakai skala fisik yang sama untuk M09 dan M10. Nomor 1-13 pada konteks M10 adalah hitungan visual bidang besar, bukan deteksi otomatis. RGB diterangkan dari intensitas float sebelum kuantisasi 8-bit agar penguatan bayangan tidak memperbesar artefak kuantisasi tampilan lama.','',
           f'![Perbandingan M09 dan M10 pada skala sama]({PREFIX}_perbandingan_M09_M10.png)','',
           '**M09:** pengguna menegaskan keramba. Susunan struktur mendukung identitas tersebut, sehingga kelas operasional area keramba (3) diterima. Variasi NIR dan kandidat vegetasi tetap dicatat sebagai campuran penutup; penerimaan label area tidak menyatakan seluruh material setiap piksel merupakan struktur keramba.','',
           ('**M10:** identitas PLTS sudah dikonfirmasi pengguna setelah peninjauan bentuk, skala dan konfigurasi 13 bidang besar. M10 dikeluarkan dari pelatihan empat kelas sebagai objek lain (kode 99). Konfirmasi ini menetapkan identitas objek pada gambar; batas resmi operator belum dipetakan.' if pv_confirmed else '**M10:** peninjauan ulang memberi inferensi sangat kuat bahwa objek merupakan bagian PLTS terapung. Ada 13 bidang luas homogen dan konfigurasi yang konsisten dengan keterangan resmi. M10 dikeluarkan dari pelatihan empat kelas sebagai objek lain (kode 99). Identitas ini merupakan inferensi berbukti; belum berupa pencocokan dengan footprint resmi operator.'),'',
           'Keterangan resmi ESDM menyebut 13 pulau panel PLTS Cirata. Masdar menyatakan fasilitas sudah diresmikan pada November 2023, sebelum pengamatan ini. Bukti tersebut mendukung identitas fasilitas, tidak menyediakan kelas atau batas tepat setiap piksel.','',
           '| Area | Putusan peninjauan ulang |', '|---|---|',
           '| M01-M02 | Label visual jernih optik dipertahankan; bukan pengukuran mutu air. |',
           '| M03-M04 | Kelas keruh ditarik; 99, belum pasti keruh/dasar dangkal. Tidak masuk label pelatihan. |',
           '| M05-M06 | Alga/gulma diterima melalui konfirmasi pengguna; spesies tidak ditentukan. |',
           '| M07-M08 | Keramba diterima melalui konfirmasi pengguna; piksel dapat mencakup air sela. |',
           '| M09 | Keramba (3) diterima setelah penegasan pengguna; catatan campuran penutup tetap. |',
           ('| M10 | Identitas PLTS dikonfirmasi pengguna; objek lain, dikeluarkan dari empat kelas (99). |' if pv_confirmed else '| M10 | Indikasi sangat kuat PLTS terapung; objek lain, dikeluarkan dari empat kelas (99). |'),' ',
           '### Pemeriksaan respons NIR pada geometri yang sama','',
           'Angka berikut adalah reflektansi B8 yang diukur setelah geometri manual dipilih. Statistik hanya pendukung interpretasi, bukan threshold pembuat label atau ukuran akurasi.','',
           '| Area | B8 minimum | B8 median | B8 P90 | B8 maksimum |', '|---|---:|---:|---:|---:|']
    for f in features:
        p=f['properties'];b=p['source_spectral_summary']['B8']
        lines.append(f"| {p['annotation_id']} | {b['min']:.4f} | {b['p50']:.4f} | {b['p90']:.4f} | {b['max']:.4f} |")
    lines += ['', 'Median M09 yang rendah tidak meniadakan vegetasi: rentang di dalam poligon besar, sehingga median saja dapat menyembunyikan bercak kecil. P1/P2 pada gambar adalah titik sumber yang diperiksa, bukan kelas yang dihasilkan otomatis.','',
              '### Koreksi pada anotasi M03','',
              'Poligon usulan keruh M03 sebelumnya memasukkan bercak bersinyal vegetasi. Ini kekeliruan batas anotasi awal; batas dipersempit berdasarkan peninjauan RGB/NIR sumber. Riwayat simpul dan alasan revisi disimpan pada GeoJSON. Kelas keruh kemudian ditarik menjadi 99 karena pengaruh dasar belum tersingkirkan. Tanggapan lama tetap sebagai riwayat.','',
              f'![Batas lama dan koreksi M03]({PREFIX}_koreksi_M03.png)','',
              '### Pemeriksaan khusus M03/M04: keruh atau dasar dangkal','',
              '**FAKTA:** poligon dan piksel yang sama diperiksa pada citra 5 Mei 2025 dan 22 Juni 2026. Kedua tanggal lolos mask kualitas ketat pada seluruh inti M03/M04. RGB dan komposit NIR ditampilkan dengan rentang tetap antartanggal; warna semu bukan kelas. Lolos mask kualitas tidak membuktikan identitas objek.','',
              f"![Perbandingan air pucat pada dua tanggal]({water['image']})",'',
              '**ASUMSI YANG MASIH TERBUKA:** dasar dangkal berwarna terang/hijau maupun bahan tersuspensi dapat memengaruhi warna air; keduanya dapat terjadi bersamaan. Air gelap atau NIR rendah tidak otomatis membuktikan air dalam/jernih.','',
              '| Area | B8 median 2025 | B8 median 2026 | Temuan dan batas kesimpulan |',
              '|---|---:|---:|---|']
    for case in water['cases']:
        b8=case['source_band_medians']['B8']
        lines.append(f"| {case['annotation_id']} | {b8['median_20250505']:.4f} | {b8['median_20260622']:.4f} | {case['interpretation']} |")
    lines += ['',
              '**FAKTA RUJUKAN:** studi sonar Cirata oleh Wijayanti dkk. (2025), Tabel 1, memuat 22 titik (2,1-45,9 m). Seluruh poligon M03/M04 berada di selatan lintang titik paling selatan yang dilaporkan (-6,770611111). Peta studi menggunakan kriging; warna peta pada lokasi ini tidak dianggap pengukuran kedalaman langsung. Tanggal ukur yang cocok dengan 5 Mei 2025 tidak tersedia. Tanda bujur titik 5-22 tercetak negatif; tidak dikoreksi diam-diam untuk menetapkan kedalaman terdekat.','',
              '**PUTUSAN / PERLU VERIFIKASI:** M03/M04 belum terkonfirmasi sebagai keruh maupun dangkal. Keduanya kode 99 dan tidak disetujui untuk pelatihan. Untuk menyelesaikan dua kasus ini dibutuhkan bukti setempat yang membedakan pengaruh dasar/kedalaman dari kondisi air pada waktu yang sesuai; pemeriksaan area lain tetap dapat berjalan. Tidak dihitung kedalaman atau NTU dari warna RGB.','']
    for ref in WATER_REFERENCES:
        lines += [f"- [{ref['title']}]({ref['url']}): {ref['finding']} Batas bukti: {ref['limit']}"]
        if ref.get('local_file'):
            lines += [f"  Salinan sumber: [PDF lokal](../../{ref['local_file']})."]
    lines += ['', 'Rincian angka, rentang tampilan dan hash sumber ada di [rekaman pemeriksaan](verifikasi_air_pucat.json).','',
              '### Rujukan khusus identitas dan bentuk','']
    for ref in REANALYSIS_REFERENCES:
        lines += [f"- [{ref['title']}]({ref['url']}): {ref['finding']} Batas bukti: {ref['limit']}"]
    lines += ['',
           '## Gambar yang perlu ditinjau','',
           f'![Lokasi anotasi]({PREFIX}_lokasi_anotasi_manual.png)','']
    for label in [0,1,2,3,99]:
        lines += [f'### {DISPLAY_NAMES[label]}','',f'![Kelompok tampilan {label}]({PREFIX}_anotasi_manual_{label}.png)','']
    lines += ['## Alasan setiap anotasi','']
    for f in features:
        p=f['properties']
        object_confirmed=(p.get('user_review') or {}).get('is_object_identity_confirmation') is True
        verify='Identitas PLTS dikonfirmasi pengguna; dikeluarkan dari empat kelas sebagai objek lain. Batas resmi fasilitas belum dipetakan.' if object_confirmed else 'Label visual area ini sudah diterima berdasarkan review pengguna; keterbatasan detail sensor tetap berlaku.' if p['approved_for_training'] else p['needs_verification']
        lines += [f"### {p['annotation_id']} — {NAMES[p['proposed_class_id']]}",'',
                  f"- **FAKTA:** {p['fact']}",f"- **ASUMSI:** {p['assumption']}",f"- **STATUS/VERIFIKASI:** {verify}",
                  f"- Piksel terpilih: {p['pixel_count']}; lolos kualitas ketat: {p['strict_quality_pixel_count']}; dalam domain OSM kandidat: {p['inside_candidate_domain_pixel_count']}. Domain OSM belum menjadi kebenaran garis air.",'']
        if p.get('user_review'):
            u=p['user_review']
            lines += [f"- **TANGGAPAN PENGGUNA:** {u['summary']}",f"- Pernyataan: {u['statement']}"]
            if u.get('clarification'):lines += [f"- Klarifikasi lokasi/kepastian: {u['clarification']}"]
            if u.get('confirmed_class_id') is not None:
                lines += [f"- Kelas yang disebut pengguna: {u['confirmed_class_id']}; cakupan: {u.get('confirmation_scope','area yang ditampilkan')}; diterima untuk penyusunan dataset: {p['approved_for_training']}."]
            if u.get('is_object_identity_confirmation'):
                lines += [f"- **IDENTITAS TERKONFIRMASI:** {u['confirmed_object_identity']}; cakupan: {u['confirmation_scope']}."]
            if u.get('reconciliation_reason'):lines += [f"- **REKONSILIASI:** {u['reconciliation_reason']}"]
            if not u.get('is_class_confirmation') and not u.get('is_object_identity_confirmation'):
                lines += ['- Kelas belum dikonfirmasi; kode 99 menahan area ini dari label pelatihan.','']
        lines += [f"- **TINJAU ULANG {REANALYSIS_DATE}:** {p['ai_reanalysis']['conclusion']}",'']
    lines += ['## Data anotasi dan integritas','',
              f'Geometri WGS84 dan catatan per area: [GeoJSON usulan](../../dataset/label_sampel/{PREFIX}_anotasi_manual.geojson). Geometri ekspor mengikuti footprint piksel 10 m terpilih; simpul digitasi asli disimpan pada vertices_col_row. Ini tidak mengklaim ketelitian batas di bawah resolusi citra.',
              f'Mask berkoordinat: [{PREFIX}_mask_anotasi_manual.tif]({PREFIX}_mask_anotasi_manual.tif). Nilai 0/1/2/3 adalah kelas operasional, 99 adalah belum pasti/objek lain, 255 belum dilabeli (nodata). Tidak ada sampel keruh (1) yang sudah disahkan dalam sepuluh area ini. Nilai 255 tidak menyatakan air atau ketiadaan gulma. Kelompok lembar gambar bukan nilai kelas; M03/M04 tetap di lembar bernomor 1 dengan anotasi 99 agar tautan lama tetap berlaku.','',
              'Peninjau telah melihat label dan peta proyek pada percakapan sebelumnya; anotasi ini tidak diklaim buta terhadap riwayat tersebut. Digitasi awal memakai tampilan sumber tanpa overlay prediksi dan tanpa nilai NDVI/FAI. Peninjauan ulang 20 November menambahkan statistik band, perbandingan skala fisik dan rujukan resmi khusus identitas fasilitas. Tidak ada threshold yang menghasilkan label atau pelatihan model baru.','',
              f"Label sementara 32 petak, label percontohan 16 petak, empat TIFF sumber, model, split dan skor validasi memiliki hash yang sama sebelum/sesudah. Jumlah area disetujui untuk pelatihan: {summary['approved_for_training_area_count']}. Catatan review dipisahkan dari konfirmasi kelas.",'',
              'Keputusan review diperbarui pada berkas anotasi yang sama. Untuk penyusunan dataset gunakan fitur approved_for_training=true; mask juga memuat area usulan yang belum diterima. Penggabungan dataset dan pemisahan sampel dilakukan sebelum eksperimen berikutnya; skrip ini tidak melatih ulang model.','',
              'Reproduksi: `python -m scripts.anotasi_visual_manual`. Pengulangan memakai nama berkas yang sama dan mempertahankan keputusan review pengguna yang sudah tercatat.','']
    (DEST/'ANOTASI_MANUAL.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    DEST.mkdir(parents=True,exist_ok=True);before=fingerprints()
    old={}
    if LABEL_PATH.exists():
        previous_collection=json.loads(LABEL_PATH.read_text(encoding='utf-8'))
        assert previous_collection['source_sha256']==digest(SOURCE_PATH),'Source changed; reconcile existing manual annotations first'
        old={f['properties']['annotation_id']:f['properties'] for f in previous_collection['features']}
    with rasterio.open(SOURCE_PATH) as src:
        data=src.read();profile=src.profile;transform=src.transform;crs=src.crs
    valid=np.all(np.isfinite(data[:6])&(data[:6]!=-9999),axis=0)
    views=[stretch(data[b],valid) for b in ([2,1,0],[3,2,1],[5,4,2])]
    bright=bright_source_rgb(data,valid)
    with rasterio.open(ROOT/f'hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif') as src:
        quality=src.read(1).astype(bool)
    with rasterio.open(ROOT/f'hasil/mask_waduk/{PREFIX}_mask_waduk.tif') as src:
        domain=src.read(1).astype(bool)
    mask=np.full(valid.shape,255,dtype='uint8');features=[]
    for a in ANNOTATIONS:
        polygons=[]
        for ring in a['rings']:
            assert all(0<=c<=valid.shape[1] and 0<=r<=valid.shape[0] for c,r in ring)
            poly=Polygon([transform*(c,r) for c,r in ring]);assert poly.is_valid and poly.area>0
            polygons.append(poly)
        geom=mapping(polygons[0]) if len(polygons)==1 else {'type':'MultiPolygon','coordinates':[mapping(p)['coordinates'] for p in polygons]}
        inside=rasterize([(geom,1)],out_shape=valid.shape,transform=transform,dtype='uint8').astype(bool)
        digitized_count=int(inside.sum())
        invalid_source_count=int((inside&~valid).sum())
        rejected_quality_count=int((inside&valid&~quality).sum())
        inside &= valid&quality
        assert inside.any() and not (mask[inside]!=255).any(),f"Empty/overlapping annotation: {a['id']}"
        # Export the selected pixel footprints. Digitized diagonal edges can
        # pass exactly through pixel centers, making round-trip rasterization
        # sensitive to submillimetre projection error. Pixel footprints keep
        # all selected centers strictly inside and preserve manual selections.
        footprint=unary_union([shape(g) for g,value in shapes(inside.astype('uint8'),mask=inside,transform=transform) if value==1])
        wgs=transform_geom(crs,'EPSG:4326',mapping(footprint),precision=-1);assert shape(wgs).is_valid
        restored=transform_geom('EPSG:4326',crs,wgs)
        check=rasterize([(restored,1)],out_shape=valid.shape,transform=transform,dtype='uint8').astype(bool)
        assert np.array_equal(inside,check),'WGS84 round trip changed selected pixels'
        props={'annotation_id':a['id'],'proposed_class_id':a['label'],'proposed_class_name':NAMES[a['label']],
               'display_group':a.get('display_group',a['label']),
               'label_semantics':'operational_visual_area_class_at_source_resolution_not_pure_material',
               'source_scene':PREFIX,'source_acquisition_date':'2025-05-05','annotation_date':'2026-11-19',
               'reviewer':'AI visual interpretation; prior project labels/maps have been seen',
               'method':'manually digitized from source RGB/NIR/SWIR; not index/model generated',
               'status':'proposed_pending_user_review','visual_confidence':a['confidence'],
               'fact':a['fact'],'assumption':a['assumption'],'needs_verification':a['verify'],
               'vertices_col_row':a['rings'],'context_center_col_row':a['center'],'source_crs':str(crs),
               'geometry_represents':'10m_selected_pixel_footprints_from_manual_digitization',
               'pixel_count':int(inside.sum()),'strict_quality_pixel_count':int((inside&quality).sum()),
               'digitized_pixel_count_before_quality':digitized_count,
               'excluded_invalid_source_pixels':invalid_source_count,
               'excluded_strict_quality_pixels':rejected_quality_count,
               'inside_candidate_domain_pixel_count':int((inside&domain).sum()),
               'digitized_polygon_area_m2':float(sum(p.area for p in polygons)),
               'nominal_selected_pixel_area_m2':int(inside.sum())*abs(transform.a*transform.e-transform.b*transform.d),
               'role':'development_visual_review_not_independent_accuracy_sample',
               'user_review':None,'approved_for_training':False}
        props['last_visual_review_date']=REANALYSIS_DATE
        props['source_spectral_summary']={}
        for index,name in enumerate(['B2','B3','B4','B8','B11','B12']):
            quantiles=np.quantile(data[index,inside],[0,.1,.5,.9,1])
            props['source_spectral_summary'][name]={key:round(float(value),6) for key,value in zip(['min','p10','p50','p90','max'],quantiles)}
        props['ai_reanalysis']={'date':REANALYSIS_DATE,'conclusion':REANALYSIS_NOTES[a['id']],
                                'method':'same_scale_source_visual_review_with_post_digitization_band_summary',
                                'uses_model_predictions':False,'uses_index_threshold_to_label':False}
        if a['id'] in MANUAL_REVISIONS:
            props['annotation_revision_history']=[MANUAL_REVISIONS[a['id']]]
        if a['id']=='M09':
            props['mixed_cover_caveat']=True
            props['ai_reanalysis'].update(object_context='cage_array_with_vegetation_candidates',
                pixel_label_decision='accept_operational_cage_area_3_with_mixed_cover_caveat',
                inspected_source_pixels_row_col=[[396,321],[398,324]],
                inspected_B8=[float(data[3,396,321]),float(data[3,398,324])])
        if a['id']=='M10':
            props['ai_reanalysis'].update(object_context='strong_inference_floating_PV',
                pixel_label_decision='exclude_other_object_from_four_classes_99',
                manually_visible_unit_count=len(PV_UNIT_CENTERS),unit_centers_col_row=PV_UNIT_CENTERS,
                approximate_whole_unit_envelope_col_row=[1018,180,1062,204],
                reference_urls=[ref['url'] for ref in REANALYSIS_REFERENCES[:2]])
        previous=old.get(a['id'])
        if previous:
            same_geometry=previous['vertices_col_row']==json.loads(json.dumps(a['rings']))
            same=same_geometry and previous['proposed_class_id']==a['label']
            revision=MANUAL_REVISIONS.get(a['id'],{})
            documented_revision=(not previous.get('approved_for_training')
                and not (previous.get('user_review') or {}).get('is_class_confirmation')
                and previous['vertices_col_row']==json.loads(json.dumps(revision.get('previous_vertices_col_row')))
                and previous['proposed_class_id']==a['label'])
            class_revision=LABEL_REVISIONS.get(a['id'],{})
            documented_class_revision=(same_geometry
                and previous['proposed_class_id']==class_revision.get('previous_class_id')
                and a['label']==class_revision.get('new_class_id'))
            if previous.get('user_review') is not None or previous.get('approved_for_training'):
                assert same or documented_revision or documented_class_revision,'Reviewed geometry/class changed; explicit reconciliation needed'
            if same or documented_revision or documented_class_revision:
                for key in ['user_review','approved_for_training','status']:
                    props[key]=previous.get(key,props[key])
            if previous.get('label_revision_history'):
                props['label_revision_history']=previous['label_revision_history'][:]
            if documented_class_revision:
                props.setdefault('label_revision_history',[]).append(class_revision)
            if documented_revision and not same:
                props['status']='manual_boundary_revised_pending_class_review'
                if props.get('user_review'):
                    props['user_review']=dict(props['user_review'],scope_note='Tanggapan merujuk poligon lama. Revisi batas pada 20 November belum dikonfirmasi pengguna.')
        reconcile_latest_feedback(props)
        if props['approved_for_training']:
            assert props['user_review']['is_class_confirmation'] and props['user_review']['confirmed_class_id']==props['proposed_class_id'],'Accepted label conflicts with user review'
        props['object_identity_confirmed']=(props.get('user_review') or {}).get('is_object_identity_confirmation') is True
        if props['object_identity_confirmed']:
            props['object_identity']=props['user_review']['confirmed_object_identity']
        features.append({'type':'Feature','geometry':wgs,'properties':props});mask[inside]=a['label']
    collection={'type':'FeatureCollection','name':f'{PREFIX}_anotasi_manual',
                'scope':'manual AI visual annotations with user review; active training dataset unchanged',
                'source_sha256':digest(SOURCE_PATH),'features':features}
    save_json(LABEL_PATH,collection)
    write_raster(DEST/f'{PREFIX}_mask_anotasi_manual.tif',mask[None],profile,['manual_visual_proposal_0_1_2_3_99_unlabelled255'],255,
                 source_sha256=digest(SOURCE_PATH),annotation_sha256=digest(LABEL_PATH),
                 label_status='mixed_review_status_use_GeoJSON_approved_for_training_filter',unlabelled_value='255',review_value='99')
    with rasterio.open(DEST/f'{PREFIX}_mask_anotasi_manual.tif') as src:
        assert src.crs==crs and src.transform==transform and src.nodata==255
        assert np.array_equal(src.read(1),mask)
    images=sheets(views,mask,features,bright)
    images.append(comparison_sheet(bright,features))
    images.append(correction_sheet(bright,views[1],features))
    water=water_evidence(data,profile,features)
    images.append(water['image'])
    after=fingerprints();assert before==after,'Active inputs changed during manual annotation export'
    reviewed=[f['properties']['annotation_id'] for f in features if f['properties'].get('user_review')]
    confirmed=[f['properties']['annotation_id'] for f in features if (f['properties'].get('user_review') or {}).get('is_class_confirmation') is True]
    approved=sum(f['properties']['approved_for_training'] for f in features)
    accepted_ids=[f['properties']['annotation_id'] for f in features if f['properties']['approved_for_training']]
    confirmed_objects=[f['properties']['annotation_id'] for f in features if f['properties']['object_identity_confirmed']]
    held_ids=[f['properties']['annotation_id'] for f in features if not f['properties']['approved_for_training'] and not f['properties']['object_identity_confirmed']]
    summary={'scope':'manual_visual_review_on_one_scene_not_final_accuracy','scene':PREFIX,
             'annotation_count':len(features),'selected_pixel_count':int((mask!=255).sum()),
             'pixels_per_proposed_class':{str(k):int((mask==k).sum()) for k in COLORS},
             'areas_per_proposed_class':dict(Counter(str(a['label']) for a in ANNOTATIONS)),
             'source_and_active_inputs_before':before,'source_and_active_inputs_after':after,
             'annotation_sha256':digest(LABEL_PATH),'script_sha256':digest(Path(__file__)),
             'new_user_confirmed_labels':len(accepted_ids),'images':images,'source_only_visual_review':False,
             'initial_digitization_source_only':True,'last_visual_review_date':REANALYSIS_DATE,
             'reanalysis_references':REANALYSIS_REFERENCES,
             'mixed_pixel_annotation_ids':['M09'],'excluded_other_object_annotation_ids':['M10'],
             'mixed_cover_caveat_does_not_revoke_operational_area_identity':True,
             'accepted_pixel_count':sum(f['properties']['pixel_count'] for f in features if f['properties']['approved_for_training']),
             'water_ambiguity_evidence':'hasil/review_tubes/verifikasi_air_pucat.json',
             'manually_revised_annotation_ids':list(MANUAL_REVISIONS),
             'reviewed_annotation_count':len(reviewed),'class_confirmed_annotation_count':len(confirmed),
             'accepted_annotation_ids':accepted_ids,'pending_interpretation_annotation_ids':held_ids,
             'user_confirmed_other_object_ids':confirmed_objects,
             'approved_for_training_area_count':approved,
             'prior_project_labels_and_maps_seen':True,'model_retrained':False}
    save_json(DEST/'ringkasan_anotasi_manual.json',summary);write_report(features,summary,images,water)
    for path in [ROOT/'dataset/label_sampel/catatan_sumber_dan_review.json',DEST/'manifest_review.json']:
        obj=json.loads(path.read_text(encoding='utf-8'));obj['manual_visual_annotation']={
            'scene':PREFIX,'report':'hasil/review_tubes/ANOTASI_MANUAL.md','annotation_count':len(features),
            'label_file':str(LABEL_PATH.relative_to(ROOT)).replace('\\','/'),
            'status':'partial_visual_acceptance_with_unresolved_reviews' if confirmed else 'reviewed_without_class_confirmation' if reviewed else 'AI_visual_proposals_pending_confirmation',
            'reviewed_annotation_ids':reviewed,'class_confirmed_annotation_ids':confirmed,
            'accepted_annotation_ids':accepted_ids,'pending_interpretation_annotation_ids':held_ids,
            'user_confirmed_other_object_ids':confirmed_objects,
            'last_visual_review_date':REANALYSIS_DATE,
            'reanalysis_conclusions':{f['properties']['annotation_id']:f['properties']['ai_reanalysis']['conclusion'] for f in features},
            'review_notes':{f['properties']['annotation_id']:f['properties']['user_review']['summary'] for f in features if f['properties'].get('user_review')},
            'model_or_active_labels_changed':False}
        save_json(path,obj)
    from scripts.siapkan_review_tubes import write_report as refresh_report
    refresh_report()
    print(json.dumps({k:summary[k] for k in ['annotation_count','selected_pixel_count','pixels_per_proposed_class','new_user_confirmed_labels','model_retrained']},indent=2))


if __name__=='__main__':main()
