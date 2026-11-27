"""Audit lokasi bertanda biru pada screenshot pengguna; tidak membuat ground truth.

Registrasi tampilan: panel tengah screenshot x584:1157, panel kanan
x1174:1746. Tinggi render cocok 609 piksel, origin y4; crop screenshot
memotong sekitar tiga piksel bawah. Kesesuaian RGB diuji pada panel tengah.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from PIL import Image, ImageDraw, ImageFilter

from scripts.eksperimen_ml_tubes import ROOT, OUT, save, read_scene, sha, COLORS
from scripts.olah_pra_tubes import stretch, font
from scripts.siapkan_review_tubes import REVIEW, opening
from pipeline_pcd import compute_ndvi_and_fai

SCREENSHOT=ROOT/'arsip/eksplorasi_citra/cirata_20260622_anotasi_pengguna.png'
ATTACHMENT=Path('C:/Users/Lenovo/AppData/Local/Temp/codex-clipboard-59be3268-3688-404e-81f1-e4b746130645.png')


def stats(values):
    finite=np.asarray(values)[np.isfinite(values)]
    if not finite.size:return None
    lo,median,hi=np.percentile(finite,[10,50,90])
    return {"p10":float(lo),"median":float(median),"p90":float(hi)}


def masks_from_screenshot():
    image=np.asarray(Image.open(SCREENSHOT).convert('RGB'))
    results={}
    for name,left,right in [('blue_middle',584,1157),('blue_right',1174,1746)]:
        a=image[:,left:right]
        blue=(a[...,0]<60)&(a[...,1]>85)&(a[...,1]<205)&(a[...,2]>180)
        # Include thin anti-aliased gaps, then fill the closed hand-drawn contour.
        lines=Image.fromarray(blue.astype('uint8')*255).filter(ImageFilter.MaxFilter(3))
        filled=lines.copy();ImageDraw.floodfill(filled,(0,0),128)
        interior=np.asarray(filled)==0
        rr,cc=np.where(interior)
        if len(rr)<100:raise RuntimeError('Garis biru tidak membentuk area tertutup yang memadai.')
        native_canvas=Image.new('L',(right-left,609),0)
        native_canvas.paste(Image.fromarray(interior.astype('uint8')*255),(0,-4))
        mask=np.asarray(native_canvas.resize((1578,1683),Image.Resampling.NEAREST))>0
        core=np.asarray(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MinFilter(5)))>0
        results[name]={'mask':mask,'core':core,'mapping':{'screenshot_panel_x':[left,right], 'render_top_y':4,
            'render_height':609,'native_shape':[1683,1578], 'core_erosion_pixels':2,
            'screenshot_hole_pixels':len(rr),'approximate_registration':True,
            'spatial_caution':'Hand-drawn approximate ROI; core excludes 20m border; not a pixel label boundary'}}
    return results,image


def inspect_scene(prefix,regions):
    sr,quality,domain,profile=read_scene(prefix)
    raw=sr.transpose(2,0,1)
    valid=np.all(np.isfinite(raw)&(raw!=-9999),axis=0)
    ndvi,fai,_=compute_ndvi_and_fai(sr[...,2],sr[...,3],sr[...,4])
    denom=sr[...,1]+sr[...,4]
    mndwi=np.divide(sr[...,1]-sr[...,4],denom,out=np.full(denom.shape,np.nan),where=np.abs(denom)>1e-6)
    with rasterio.open(ROOT/f'dataset/citra_satelit/{prefix}_multiband.tif') as src:scl=src.read(7)
    with rasterio.open(OUT/f'{prefix}_prediksi_eksploratif.tif') as src:
        pred=src.read([1,2]);selected=src.read(6) if src.count>=10 else None;accepted=src.read(8) if src.count>=10 else None
    with rasterio.open(REVIEW/f'{prefix}_usulan_pcd.tif') as src:
        pcd=src.read([2,3]);new_pcd=src.read([5,6,7]) if src.count>=7 else None
    report={}
    for name,region in regions.items():
        mask=region['core'];eligible=mask&quality&valid
        rr,cc=np.where(mask)
        geom=[transform_geom(profile['crs'],'EPSG:4326',g) for g,v in shapes(mask.astype('uint8'),mask=mask,transform=profile['transform']) if v==1]
        report[name]={'roi_core_pixels':int(mask.sum()),'strict_valid_pixels':int(eligible.sum()),
            'SCL_counts':{str(int(v)):int((scl[mask]==v).sum()) for v in np.unique(scl[mask])},
            'inside_OSM':int((mask&domain).sum()),'NDVI':stats(ndvi[eligible]),'FAI':stats(fai[eligible]),
            'MNDWI':stats(mndwi[eligible]),'bands':{b:stats(sr[...,i][eligible]) for i,b in enumerate(['B2','B3','B4','B8','B11','B12'])},
            'green_before_opening':int(((pcd[0]==1)&eligible).sum()),
            'green_after_opening':int(((pcd[1]==1)&eligible).sum()),
            'B_counts':{str(k):int(((pred[0]==k)&mask).sum()) for k in [0,1,2,3,99]},
            'C_counts':{str(k):int(((pred[1]==k)&mask).sum()) for k in [0,1,2,3,99]},
            'approximate_core_geometries_WGS84':geom,
            'native_bbox_rows_cols':[int(rr.min()),int(rr.max()+1),int(cc.min()),int(cc.max()+1)],
            'ground_truth_accepted':False}
        if new_pcd is not None:
            report[name]['revision']={
                'learned_signal_pixels':int(((new_pcd[0]==1)&eligible).sum()),
                'raw_C_weed_pixels':int(((new_pcd[1]==1)&eligible).sum()),
                'candidate_weed_alert_pixels':int(((new_pcd[0]==1)&(new_pcd[1]==1)&eligible).sum()),
                'supported_weed_alert_pixels':int(((new_pcd[2]==1)&eligible).sum()),
                'alert_review_pixels':int(((new_pcd[2]==255)&eligible).sum()),
                'raw_C_counts':{str(k):int(((selected==k)&mask).sum()) for k in [0,1,2,3,99]},
                'accepted_C_counts':{str(k):int(((accepted==k)&mask).sum()) for k in [0,1,2,3,99]},
                'scope':'known diagnostic case only; no new reference labels or independent accuracy'}
    # One zoom per scene; same window and local shared stretch for both blue areas.
    union=np.logical_or.reduce([r['mask'] for r in regions.values()])
    rr,cc=np.where(union);r0=max(0,int(rr.min())-35);r1=min(sr.shape[0],int(rr.max())+36)
    c0=max(0,int(cc.min())-35);c1=min(sr.shape[1],int(cc.max())+36)
    box=np.s_[r0:r1,c0:c1];v=valid[box];patch=raw[:,r0:r1,c0:c1]
    active_map=accepted if accepted is not None else pred[1]
    displays=[stretch(patch[[2,1,0]],v),stretch(patch[[3,2,1]],v),stretch(patch[[5,4,2]],v),COLORS[active_map[box]].copy()]
    canvas=Image.new('RGB',(1520,760),'white');d=ImageDraw.Draw(canvas)
    d.text((15,10),prefix+' | PEMERIKSAAN AREA BIRU (GEOMETRI PERKIRAAN)',font=font(21),fill='black')
    d.text((15,42),'RGB/NIR/SWIR: kontras lokal. Batas putih=area tengah; kuning=area kanan screenshot. Hijau tidak ditumpuk.',font=font(15),fill='black')
    names=['RGB lokal','NIR-R-G lokal','SWIR2-SWIR1-R lokal','C revisi, abu=perlu review']
    for i,(array,title) in enumerate(zip(displays,names)):
        for j,region in enumerate(regions.values()):
            m=region['core'][box]
            edge=m & ~(np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(3)))>0)
            array[edge]=[255,255,255] if j==0 else [255,220,0]
        pic=Image.fromarray(array)
        factor=min(365/pic.width,555/pic.height)
        pic=pic.resize((round(pic.width*factor),round(pic.height*factor)),Image.Resampling.NEAREST)
        x=15+i*380;canvas.paste(pic,(x,100));d.text((x,75),title,font=font(15),fill='black')
    d.text((15,675),'C revisi: biru=jernih optik; coklat=keruh; hijau=alga/gulma; ungu=keramba; abu=99 (bukan ketiadaan objek).',font=font(15),fill='black')
    d.text((15,705),'Sumber tetap 10/20 m. Rujukan independen belum ada. Indeks dan model bukan verifikasi identitas objek.',font=font(15),fill='black')
    d.text((15,735),'Batas WGS84, statistik indeks, kualitas dan jumlah prediksi disimpan di manifest_review.json.',font=font(14),fill='black')
    canvas.save(REVIEW/f'{prefix}_area_biru_review.png')
    return report,raw,valid,profile


def northwest_context():
    canvas=Image.new('RGB',(2000,880),'white');d=ImageDraw.Draw(canvas)
    d.text((15,10),'BARAT LAUT CIRATA | KONTEKS KERAMBA/CAMPURAN MENURUT PENGGUNA',font=font(21),fill='black')
    d.text((15,43),'Jendela konteks perkiraan, bukan poligon kelas murni. Kotak ini tidak dipakai membuat label latih baru.',font=font(16),fill='black')
    bbox=np.s_[350:700,250:780]
    for row,prefix in enumerate(['cirata_20250505','cirata_20260622']):
        sr,q,domain,p=read_scene(prefix);raw=sr.transpose(2,0,1);patch=raw[:,350:700,250:780]
        valid=np.all(np.isfinite(patch)&(patch!=-9999),axis=0)
        rgb=stretch(patch[[2,1,0]],valid);nir=stretch(patch[[3,2,1]],valid)
        with rasterio.open(REVIEW/f'{prefix}_usulan_pcd.tif') as src:
            green=src.read(3)[bbox]==1
            green_new=((src.read(5)[bbox]==1)&(src.read(6)[bbox]==1)) if src.count>=7 else green
        overlay=rgb.copy();overlay[green]=[45,220,60]
        with rasterio.open(OUT/f'{prefix}_prediksi_eksploratif.tif') as src:
            pred=src.read(8 if src.count>=10 else 2)[bbox]
            raw_pred=src.read(6 if src.count>=10 else 2)[bbox]
        overlay_new=rgb.copy();overlay_new[green_new]=[45,220,60];overlay_new[(raw_pred==3)]=[185,65,175]
        for col,(array,title) in enumerate([(rgb,'RGB lokal'),(nir,'NIR-R-G lokal'),(overlay,'Hijau lama: dua indeks'),(overlay_new,'Revisi kandidat: hijau/ungu'),(COLORS[pred],'C revisi; abu=review')]):
            image=Image.fromarray(array);image=image.resize((380,251),Image.Resampling.NEAREST)
            x=15+col*400;y=100+row*345
            d.text((x,y),prefix+' | '+title,font=font(14),fill='black');canvas.paste(image,(x,y+30))
    d.text((15,810),'Model C: biru=jernih optik; coklat=keruh; hijau=alga/gulma; ungu=keramba. Warna model bukan label rujukan.',font=font(15),fill='black')
    d.text((15,845),'Pola struktur, vegetasi dan air dapat bercampur. Kontras lokal dan pembesaran tidak menambah detail sensor 10/20 m.',font=font(15),fill='black')
    canvas.save(REVIEW/'cirata_keramba_baratlaut_review.png')


def main():
    if not SCREENSHOT.exists():
        shutil.copyfile(ATTACHMENT,SCREENSHOT)
    regions,screenshot=masks_from_screenshot()
    result={'source_screenshot_sha256':sha(SCREENSHOT),'annotation_interpretation':'Two different hand-drawn ROIs checked separately; approximate positioning, not accepted labels',
            'registration':{name:r['mapping'] for name,r in regions.items()},'scenes':{}}
    for prefix in ['cirata_20250505','cirata_20260622']:
        scene,raw,valid,profile=inspect_scene(prefix,regions)
        result['scenes'][prefix]=scene
        if prefix.endswith('20260622'):
            # Verify screenshot alignment from natural RGB, excluding blue/white and changed boundaries.
            rgb=stretch(raw[[2,1,0]],valid)
            pic=np.asarray(Image.fromarray(rgb).resize((573,609),Image.Resampling.BICUBIC))
            rr,cc=np.mgrid[15:590:6,12:561:6]
            target=screenshot[rr,cc+584].astype(float)
            keep=(target[...,1]>25)&(target[...,0]>15)&(target.max(axis=2)<240)
            errors=((pic[rr-4,cc].astype(float)-target)**2).mean(axis=2)[keep]
            result['registration']['middle_panel_trimmed_RGB_RMSE_8bit']=float(np.sqrt(np.sort(errors)[:int(len(errors)*.8)].mean()))
            assert result['registration']['middle_panel_trimmed_RGB_RMSE_8bit']<15,'Registrasi RGB perlu diperiksa ulang.'
    main_area=result['scenes']['cirata_20260622']['blue_middle']
    second_area=result['scenes']['cirata_20260622']['blue_right']
    result['interpretation']={
        'middle_marker':'Closed interior more consistent with open water in same-scene diagnostics; optical clarity unresolved. Not independently verified.',
        'right_marker':'Different location with strong vegetation-like NIR response and visible patterned context; cannot accept entire region as clear open water.',
        'middle_green_fraction_after_opening':main_area['green_after_opening']/main_area['strict_valid_pixels'],
        'middle_water_class_disagreement':'User suggests clear; B and C predict turbid on all core pixels. Model and indices are not independent references.',
        'northwest':'User identifies broad cage area with vegetation mixtures. No blanket pure-cage or pure-weed labels accepted.',
        'policy':'Record failure candidate without changing thresholds, masks, training labels, model or CV scores.',
        'temporal_caution':'Same footprint checked on 2025 only for comparison; do not transfer user object identity or clear-water hypothesis across dates.',
        'annotation_caution':'Middle marker has an open narrow upper stroke; extraction uses only the closed filled interior. Both mappings approximate.'}
    assert np.all(~regions['blue_middle']['core'] | regions['blue_middle']['mask'])
    assert np.all(~regions['blue_right']['core'] | regions['blue_right']['mask'])
    path=ROOT/'dataset/label_sampel/catatan_sumber_dan_review.json';data=json.loads(path.read_text(encoding='utf-8'))
    feedback=data.setdefault('user_review_tubes',{})
    feedback['vegetation_overlay'].update(specific_locations_supplied=True,
        observation='User identifies upper-left region in both Cirata dates as cages, partly adjacent to/mixed with algae/weeds; not every pixel is pure cage.',
        spatial_scope='Broad upper-left region; no precise cage polygons supplied',accepted_as_pixel_ground_truth=False)
    feedback.setdefault('blue_area',{}).update(scene='cirata_20260622',user_hypothesis='No algae/weeds or cages; possibly optically clear water',status='requires_verification',new_labels_accepted=0)
    feedback['spatial_verification']=result
    data['model_trained']=True
    data['model_training_scope']='Exploratory models trained on provisional labels; independent evaluation pending.'
    save(path,data)
    path=REVIEW/'manifest_review.json';manifest=json.loads(path.read_text(encoding='utf-8'));manifest['user_review']=feedback;save(path,manifest)
    northwest_context()
    from scripts.siapkan_review_tubes import write_report
    write_report()
    print(json.dumps({p:{n:{k:v for k,v in s.items() if k not in ['approximate_core_geometries_WGS84','bands']} for n,s in scene.items()} for p,scene in result['scenes'].items()},indent=2))


if __name__=='__main__':main()
