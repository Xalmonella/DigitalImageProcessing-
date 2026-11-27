"""Audit kasus indeks dari prediksi validasi spasial, bukan label baru.

python -m scripts.analisis_kesalahan [--perbarui-rujukan]
Model, label, pembagian dan TIFF masukan tidak diubah. Hasil ditimpa pada
nama yang sama. Pembaruan rujukan hanya membaca metadata katalog publik.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import urllib.request

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import Point, shape
from PIL import Image, ImageDraw

from pipeline_pcd import extract_features_b, rasterize_labels_from_geojson
from scripts.eksperimen_ml_tubes import ROOT, OUT, COLORS, read_scene, save, sha, texture_samples
from scripts.model_tubes import fit_classifier, review_flags, rule_positive
from scripts.olah_pra_tubes import stretch, font

DEST=ROOT/'hasil/analisis_kesalahan'
PREFIX='cirata_20250505'
LABELS=ROOT/'dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson'
SOURCE=ROOT/f'dataset/citra_satelit/{PREFIX}_multiband.tif'
KINDS={'index_FP_cage':'Keramba usulan yang lolos aturan vegetasi',
       'index_FN_weed':'Gulma usulan yang tidak lolos aturan vegetasi'}


def input_fingerprints():
    paths=[SOURCE,LABELS,OUT/'model_eksploratif.json',OUT/'hasil_validasi_spasial.json',
           OUT/'pembagian_spasial.json',OUT/'konfigurasi_sebelum_skor.json',
           ROOT/f'hasil/mask_waduk/{PREFIX}_mask_waduk.tif',
           ROOT/f'hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif']
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths}


def pixel_geometry(profile,row,col):
    affine=profile['transform']
    ring=[affine*(col,row),affine*(col+1,row),affine*(col+1,row+1),affine*(col,row+1),affine*(col,row)]
    return transform_geom(profile['crs'],'EPSG:4326',{'type':'Polygon','coordinates':[ring]})


def reconstruct_oof(report,sr,quality):
    """Hitung ulang skor model bagian luar tanpa melatih pada kasus validasinya."""
    samples=report['revision']['samples']
    rows=np.array([p['row'] for p in samples]);cols=np.array([p['col'] for p in samples])
    labels=np.array([p['label'] for p in samples]);folds=np.array([p['fold'] for p in samples])
    xb,valid=extract_features_b(sr,quality)
    x=xb[rows,cols]
    probabilities={name:np.full((len(samples),4),np.nan) for name in ['B','C']}
    for record in report['revision']['folds']:
        fold=record['outer_fold'];train=np.array(record['train_indices']);val=np.array(record['val_indices'])
        assert set(train).isdisjoint(val) and np.all(folds[train]!=fold) and np.all(folds[val]==fold)
        lo,hi=np.percentile(x[train,3],[1,99])
        np.testing.assert_allclose([lo,hi],record['quantization_range'],atol=0,rtol=0)
        tex=texture_samples(sr[...,3],valid,rows,cols,float(lo),float(hi))
        xx={'B':x,'C':np.column_stack([x,tex])}
        for name in ['B','C']:
            family=record['inner_selection']['selected'][name]
            model=fit_classifier(family,xx[name][train],labels[train])
            probabilities[name][val]=model.predict_proba(xx[name][val])
            expected=np.array([samples[i]['selected'][name] for i in val])
            np.testing.assert_array_equal(probabilities[name][val].argmax(axis=1),expected)
        for name,other in [('B','C'),('C','B')]:
            flags=review_flags(probabilities[name][val],x[val],record['training_envelope'],probabilities[other][val].argmax(axis=1))
            np.testing.assert_array_equal(flags,[samples[i]['review_flags'][name] for i in val])
    assert all(np.isfinite(p).all() for p in probabilities.values())
    return x,probabilities,xb


def plot_metadata(profile):
    gj=json.loads(LABELS.read_text(encoding='utf-8'))
    result={}
    for feature in gj['features']:
        geom=transform_geom('EPSG:4326',profile['crs'],feature['geometry'])
        mask=rasterize([(geom,1)],out_shape=(profile['height'],profile['width']),transform=profile['transform'],dtype='uint8').astype(bool)
        rr,cc=np.where(mask)
        result[feature['properties']['plot_id']]={'geometry':shape(geom),'mask':mask,
             'r0':int(rr.min()),'r1':int(rr.max()+1),'c0':int(cc.min()),'c1':int(cc.max()+1),
             'properties':feature['properties']}
    return result,gj


def make_cases(report,sr,quality,domain,profile,x,probabilities,plots):
    samples=report['revision']['samples']
    with rasterio.open(SOURCE) as src:scl=src.read(7)
    with rasterio.open(ROOT/f'hasil/mask_waduk/{PREFIX}_mask_waduk.tif') as src:edge=src.read(3).astype(bool)
    ymap,_,_=rasterize_labels_from_geojson(str(LABELS),str(SOURCE))
    records=[];ml_errors=[]
    for index,sample in enumerate(samples):
        row,col=sample['row'],sample['col'];label=sample['label']
        assert label==int(ymap[row,col]) and label!=99
        kind=('index_FP_cage' if label==3 and sample['learned_rule'] else
              'index_FN_weed' if label==2 and not sample['learned_rule'] else None)
        ml_error=sample['selected']['C']!=label
        if kind is None and not ml_error:continue
        centre=profile['transform']*(col+.5,row+.5)
        owners=[(pid,p) for pid,p in plots.items() if p['geometry'].covers(Point(centre))]
        if len(owners)!=1:raise ValueError('Piksel kasus harus berada tepat dalam satu petak sumber.')
        plot_id,plot=owners[0]
        local_r,local_c=row-plot['r0']+1,col-plot['c0']+1
        rule=report['revision']['folds'][sample['fold']]['learned_rule']
        ndvi,fai=float(x[index,6]),float(x[index,7])
        assert bool((ndvi>rule['NDVI_gt']) and (fai>rule['FAI_gt']))==sample['learned_rule']
        geom=pixel_geometry(profile,row,col)
        point=transform_geom(profile['crs'],'EPSG:4326',{'type':'Point','coordinates':centre})['coordinates']
        r8=sr[row,col];den=float(r8[1]+r8[4])
        flags={name:int(sample['review_flags'][name]) for name in ['B','C']}
        reasons=[test for test,passed in [('NDVI',ndvi>rule['NDVI_gt']),('FAI',fai>rule['FAI_gt'])] if not passed]
        summary=(f'NDVI dan FAI melampaui threshold fold {sample["fold"]}; label petak sementara keramba.' if kind=='index_FP_cage'
                 else f'Tes yang tidak lolos: {", ".join(reasons)} pada threshold fold {sample["fold"]}.' if kind else 'Prediksi C berbeda dari label sementara.')
        item={'case_id':f'{plot_id}_r{local_r}c{local_c}','kind':kind,'plot_id':plot_id,
              'sample_index':index,'spatial_group':sample['group'],'outer_fold':sample['fold'],
              'source_date':'2025-05-05','source_product_id':'S2A_48MYT_20250505_1_L2A',
              'row_0based':row,'col_0based':col,'row_in_plot_1based':local_r,'col_in_plot_1based':local_c,
              'x_utm':centre[0],'y_utm':centre[1],'utm_crs':str(profile['crs']),
              'longitude':point[0],'latitude':point[1],
              'proposed_label':label,'proposed_label_status':'not_independent_final_ground_truth',
              'B_oof_predicted':int(sample['selected']['B']),'C_oof_predicted':int(sample['selected']['C']),
              'B_oof_review_output':int(sample['accepted']['B']),'C_oof_review_output':int(sample['accepted']['C']),
              'B_review_bits':flags['B'],'C_review_bits':flags['C'],
              'B_uncalibrated_scores':probabilities['B'][index].tolist(),
              'C_uncalibrated_scores':probabilities['C'][index].tolist(),
              'NDVI':ndvi,'FAI':fai,'MNDWI':float((r8[1]-r8[4])/den) if abs(den)>1e-6 else None,
              'NDVI_threshold_oof':rule['NDVI_gt'],'FAI_threshold_oof':rule['FAI_gt'],
              'NDVI_margin_oof':ndvi-rule['NDVI_gt'],'FAI_margin_oof':fai-rule['FAI_gt'],
              'failed_index_tests':reasons,'old_rule_positive':bool(sample['old_rule']),
              'learned_oof_rule_positive':bool(sample['learned_rule']),
              'full_development_rule_positive':bool(rule_positive(x[index],report['revision']['final_rule'])),
              'strict_quality_pass':bool(quality[row,col]),'SCL':int(scl[row,col]),
              'inside_OSM_candidate':bool(domain[row,col]),'in_20m_OSM_edge_zone':bool(edge[row,col]),
              'optical_bands_sr':{band:float(r8[i]) for i,band in enumerate(['B2','B3','B4','B8','B11','B12'])},
              'pixel_geometry_WGS84':geom,'fact':summary,
              'assumptions':['vegetation adjacent to/mixed with cages','structure response to indices','provisional label may need revision'] if label==3 else ['weaker or mixed vegetation signal','provisional label may need revision'],
              'requires_verification':'Independent finer-resolution reference, acquisition date, pixel alignment and mixed-cover decision.',
              'reference_source':None,'reference_acquisition_date':None,'review_label':None,
              'review_status':'needs_independent_reference','permitted_use':'development diagnosis, not a random independent evaluation sample',
              'location_link':f'https://www.google.com/maps/search/?api=1&query={point[1]:.7f},{point[0]:.7f}',
              'location_link_caution':'Position only; imagery shown by the map is not guaranteed to be acquired on 2025-05-05.'}
        if kind:records.append(item)
        if ml_error:ml_errors.append(dict(item,kind='ML_C_label_disagreement'))
    records.sort(key=lambda p:(p['kind'],p['plot_id'],p['row_0based'],p['col_0based']))
    return records,ml_errors


def catalog_screen(cases):
    """Read STAC metadata, including pagination; never submit a label or upload."""
    coords=[c['pixel_geometry_WGS84']['coordinates'][0] for c in cases]
    points=np.array([p for ring in coords for p in ring])
    bbox=[float(points[:,0].min()-.002),float(points[:,1].min()-.002),float(points[:,0].max()+.002),float(points[:,1].max()+.002)]
    url='https://api.imagery.hotosm.org/stac/search?'+urlencode({'bbox':','.join(map(str,bbox)),'limit':100})
    result={'provider':'OpenAerialMap STAC','documentation':'https://docs.imagery.hotosm.org/usage/using-imagery/',
            'checked_date':'2026-11-19','search_bbox_WGS84':bbox,'initial_url':url,'pages':[],
            'items':[],'complete':False,'accepted_reference_labels':0,'status':'not_started'}
    method='GET';body=None;visited=set()
    try:
        for _ in range(10):
            signature=(url,method,json.dumps(body,sort_keys=True))
            if signature in visited:raise RuntimeError('Pagination repeats; catalog result is incomplete.')
            visited.add(signature)
            data=json.dumps(body).encode() if body is not None else None
            req=urllib.request.Request(url,data=data,method=method,headers={'User-Agent':'PCD-Tubes-case-reference-audit/1.0','Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=20) as response:
                page=json.load(response)
            if page.get('type')!='FeatureCollection':raise ValueError('Expected STAC FeatureCollection.')
            result['pages'].append({'url':url,'method':method,'body':body,'returned':len(page.get('features',[]))})
            for item in page.get('features',[]):
                prop=item.get('properties',{});geom=item.get('geometry')
                covering=[]
                if geom:
                    footprint=shape(geom)
                    covering=[c['case_id'] for c in cases if footprint.covers(shape(c['pixel_geometry_WGS84']))]
                title=prop.get('title','');collection=item.get('collection','')
                elevation=any(word in f'{collection} {title} {item.get("id","")}'.lower() for word in ['glo-30','cop-dem','elevation','digital surface'])
                reason='elevation_not_optical_reference' if elevation else 'no_case_pixel_covered' if not covering else 'candidate_requires_date_resolution_and_valid_pixel_check'
                result['items'].append({'id':item.get('id'),'collection':collection,'bbox':item.get('bbox'),
                    'geometry':geom,'properties':prop,'assets':item.get('assets',{}),'links':item.get('links',[]),
                    'case_pixels_covered_by_metadata_footprint':covering,'decision':reason,'accepted_as_reference':False})
            nxt=next((link for link in page.get('links',[]) if link.get('rel')=='next'),None)
            if nxt is None:
                result.update(complete=True,status='metadata_checked');break
            url=nxt['href'];method=nxt.get('method','GET');body=nxt.get('body')
        else:result['status']='pagination_limit_incomplete'
    except Exception as error:
        result.update(status='access_failed_or_incomplete',error_type=type(error).__name__,error=str(error))
    save(DEST/'katalog_rujukan.json',result)
    return result


def draw_sheets(cases,plots,samples,sr,quality):
    mapping={(p['row'],p['col']):p for p in samples}
    raw=sr.transpose(2,0,1)
    for kind,title in KINDS.items():
        pids=sorted({c['plot_id'] for c in cases if c['kind']==kind})
        width=1700;row_h=430;height=150+row_h*len(pids)+75
        canvas=Image.new('RGB',(width,height),'white');d=ImageDraw.Draw(canvas)
        d.text((18,12),title.upper()+' | VALIDASI SPASIAL CIRATA 5 MEI 2025',font=font(23),fill='black')
        d.text((18,48),'Piksel kasus: tanda X merah pada panel konteks. Kisi kuning = petak 5x5 sampel, bukan bounding box objek.',font=font(17),fill='black')
        d.text((18,77),'RGB/NIR/SWIR memakai kontras lokal. Pembesaran nearest-neighbor tidak menambah detail sumber 10/20 m.',font=font(17),fill='black')
        for i,pid in enumerate(pids):
            plot=plots[pid];items=[c for c in cases if c['plot_id']==pid and c['kind']==kind]
            r0,r1,c0,c1=[plot[k] for k in ['r0','r1','c0','c1']]
            centre_r=(r0+r1-1)//2;centre_c=(c0+c1-1)//2
            a,b=centre_r-15,centre_c-15
            patch=raw[:,a:a+31,b:b+31]
            valid=np.all(np.isfinite(patch)&(patch!=-9999),axis=0)
            y=120+i*row_h
            wrong=sum(c['C_oof_predicted']!=c['proposed_label'] for c in items)
            d.text((18,y),f'{pid}: {len(items)} piksel kasus | fold {items[0]["outer_fold"]}, grup {items[0]["spatial_group"]} | C berbeda dari usulan: {wrong}/{len(items)} | threshold NDVI>{items[0]["NDVI_threshold_oof"]:g}, FAI>{items[0]["FAI_threshold_oof"]:g}',font=font(18),fill='black')
            for j,(bands,name) in enumerate([([2,1,0],'RGB'),([3,2,1],'NIR-R-G'),([5,4,2],'SWIR2-SWIR1-R')]):
                x=18+j*285;d.text((x,y+29),name,font=font(16),fill='black')
                pic=Image.fromarray(stretch(patch[bands],valid)).resize((248,248),Image.Resampling.NEAREST)
                pd=ImageDraw.Draw(pic)
                for v in range(6):
                    xx=(c0-b+v)*8;yy=(r0-a+v)*8
                    pd.line((xx,(r0-a)*8,xx,(r1-a)*8),fill='yellow')
                    pd.line(((c0-b)*8,yy,(c1-b)*8,yy),fill='yellow')
                for case in items:
                    xx=(case['col_0based']-b+.5)*8;yy=(case['row_0based']-a+.5)*8
                    pd.line((xx-3,yy-3,xx+3,yy+3),fill='red',width=2)
                    pd.line((xx-3,yy+3,xx+3,yy-3),fill='red',width=2)
                canvas.paste(pic,(x,y+55))
            for j,name in enumerate(['Kasus indeks (merah)','Prediksi C OOF','NDVI / FAI (kasus merah)']):
                x=873+j*273;d.text((x,y+29),name,font=font(16),fill='black')
                for r in range(5):
                    for c in range(5):
                        sample=mapping.get((r0+r,c0+c));case=next((p for p in items if p['row_0based']==r0+r and p['col_0based']==c0+c),None)
                        value=99 if sample is None else sample['selected']['C']
                        left,top=x+c*46,y+55+r*46
                        color=(255,215,215) if j!=1 and case else (245,245,245) if j!=1 else tuple(COLORS[value])
                        d.rectangle((left,top,left+45,top+45),fill=color,outline='gray')
                        if j==2 and case:
                            d.text((left+3,top+4),f'{case["NDVI"]:.3f}',font=font(12),fill='black')
                            d.text((left+3,top+25),f'{case["FAI"]:.5f}',font=font(11),fill='black')
                        else:
                            text=('X' if case else '.') if j==0 else str(value) if j==1 else ''
                            d.text((left+3,top+12),text,font=font(14),fill='black' if j!=1 else 'white')
                caption='NDVI atas, FAI bawah; r/c 1-5' if j==2 else 'r1-r5 atas-bawah; c1-c5 kiri-kanan'
                d.text((x,y+292),caption,font=font(12),fill='black')
            d.text((18,y+320),'FAKTA: label masih usulan; tahap indeks, kelas ML dan keputusan review dicatat terpisah dalam CSV/GeoJSON.',font=font(16),fill='black')
            d.text((18,y+349),'ASUMSI: campuran objek/sinyal atau label perlu ditinjau. PERLU VERIFIKASI: rujukan independen, tanggal dan posisi.',font=font(16),fill='black')
            d.text((18,y+378),'Kode C: 0=jernih optik, 1=keruh, 2=alga/gulma, 3=keramba. Skor/kode model bukan bukti identitas objek.',font=font(15),fill='black')
        d.text((18,height-48),'Lokasi dan angka tiap piksel ada di kasus_indeks.csv serta kasus_indeks.geojson. Seluruh review_label tetap kosong.',font=font(17),fill='black')
        canvas.save(DEST/('keramba_positif_indeks.png' if kind=='index_FP_cage' else 'gulma_terlewat_indeks.png'))


def export_cases(cases):
    keys=['case_id','kind','plot_id','source_date','spatial_group','outer_fold','row_0based','col_0based',
          'row_in_plot_1based','col_in_plot_1based','longitude','latitude','x_utm','y_utm','utm_crs',
          'proposed_label','proposed_label_status','NDVI','FAI','MNDWI','NDVI_threshold_oof','FAI_threshold_oof',
          'NDVI_margin_oof','FAI_margin_oof','failed_index_tests','old_rule_positive','learned_oof_rule_positive',
          'full_development_rule_positive','B_oof_predicted','C_oof_predicted','B_oof_review_output','C_oof_review_output',
          'B_review_bits','C_review_bits','B_uncalibrated_scores','C_uncalibrated_scores','SCL','strict_quality_pass',
          'inside_OSM_candidate','in_20m_OSM_edge_zone','reference_source','reference_acquisition_date','review_label','review_status','location_link']
    with (DEST/'kasus_indeks.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for case in cases:
            writer.writerow({k:json.dumps(case[k],ensure_ascii=False) if isinstance(case[k],(list,dict)) else case[k] for k in keys})
    save(DEST/'kasus_indeks.geojson',{'type':'FeatureCollection','name':'development_index_disagreements_not_ground_truth',
         'features':[{'type':'Feature','geometry':c['pixel_geometry_WGS84'],
                      'properties':{k:v for k,v in c.items() if k!='pixel_geometry_WGS84'}} for c in cases]})


def write_report(summary):
    cases=summary['cases'];fp=[c for c in cases if c['kind']=='index_FP_cage'];fn=[c for c in cases if c['kind']=='index_FN_weed']
    lines=['# Analisis kesalahan tahap indeks dan ML','',
           'Cirata, 5 Mei 2025. Status: audit pengembangan pada label sementara; bukan validasi independen. Semua skor model pada kasus utama berasal dari bagian validasi luar (OOF), bukan model yang dilatih pada piksel kasus.','',
           '## Temuan utama','',
           f"**FAKTA:** {len(fp)} piksel usulan keramba yang lolos aturan indeks tersebar pada {len({c['plot_id'] for c in fp})} petak dan {len({c['spatial_group'] for c in fp})} grup spasial. C menghasilkan kelas keramba pada {sum(c['C_oof_predicted']==3 for c in fp)}/{len(fp)} piksel tersebut. Angka 25 bukan jumlah keramba individual atau 25 kesalahan model C.",'',
           f"**FAKTA:** {len(fn)} piksel usulan gulma yang tidak lolos aturan indeks berada pada {len({c['plot_id'] for c in fn})} petak dan {len({c['spatial_group'] for c in fn})} grup. C menghasilkan gulma pada {sum(c['C_oof_predicted']==2 for c in fn)}/{len(fn)} piksel. Seluruh {sum(c['C_oof_review_output']==99 for c in fn)} piksel ditahan sebagai review oleh prosedur OOF.",'',
           '**ASUMSI:** ketidakcocokan indeks dapat berkaitan dengan vegetasi pada/di sekitar struktur, piksel campuran, respons spektral struktur, atau label petak yang belum tepat. Analisis ini tidak menetapkan salah satu penyebab sebagai fakta.','',
           '**PERLU VERIFIKASI:** rujukan independen dengan detail lebih tinggi, tanggal akuisisi yang sesuai, posisi yang selaras, dan keputusan kelas per piksel. Model yang sesuai label usulan belum mengonfirmasi label itu benar.','',
           '## Ringkasan per petak','',
           '| Petak | Jenis kasus indeks | Piksel | Fold | Grup | Prediksi C sesuai usulan | Review C |',
           '|---|---|---:|---:|---:|---:|---:|']
    for pid in sorted({c['plot_id'] for c in cases}):
        rows=[c for c in cases if c['plot_id']==pid];c=rows[0]
        lines.append(f"| {pid} | {c['kind']} | {len(rows)} | {c['outer_fold']} | {c['spatial_group']} | {sum(p['C_oof_predicted']==p['proposed_label'] for p in rows)}/{len(rows)} | {sum(p['C_oof_review_output']==99 for p in rows)} |")
    lines += ['', f"Gabungan kasus mencakup {len({c['plot_id'] for c in cases})} petak dan {len({c['spatial_group'] for c in cases})} grup. Satu grup dapat memuat petak dari kelas berbeda. Piksel satu petak bukan pengamatan independen.",'',
              '## Cara membaca dan membuka hasil','',
              '- [Lembar keramba](keramba_positif_indeks.png) dan [lembar gulma](gulma_terlewat_indeks.png): konteks RGB/NIR/SWIR, kisi posisi kasus, kelas C OOF, serta NDVI. Penyesuaian kontras hanya tampilan; tidak menambah detail 10/20 m.',
              f"- [CSV {len(cases)} piksel](kasus_indeks.csv): koordinat WGS84/UTM, ID petak, baris/kolom, nilai indeks, threshold fold, prediksi dan skor B/C OOF, flag kualitas/domain, serta kolom review kosong.",
              f"- [GeoJSON {len(cases)} footprint piksel](kasus_indeks.geojson): bisa dibuka di QGIS/GEE untuk mencocokkan lokasi dengan rujukan. Geometri adalah footprint nominal piksel, bukan delineasi objek keramba.",
              '- [Ringkasan mesin dan seluruh fakta/asumsi per kasus](ringkasan_analisis.json). Tautan lokasi di CSV hanya penunjuk posisi; tanggal citra pada peta daring tidak otomatis 5 Mei 2025.','',
              '## Daftar kasus dan tes indeks yang menentukan','',
              '| ID kasus | Label usulan | Lon | Lat | NDVI | FAI | NDVI> / FAI> fold | Tes tidak lolos | C OOF / review |',
              '|---|---:|---:|---:|---:|---:|---|---|---|']
    for c in cases:
        lines.append(f"| {c['case_id']} | {c['proposed_label']} | {c['longitude']:.7f} | {c['latitude']:.7f} | {c['NDVI']:.5f} | {c['FAI']:.6f} | {c['NDVI_threshold_oof']:g} / {c['FAI_threshold_oof']:g} | {', '.join(c['failed_index_tests']) or '-'} | {c['C_oof_predicted']} / {c['C_oof_review_output']} |")
    lines += ['', 'Threshold OOF dipelajari hanya dari latih tiap fold dan dicatat pada tabel. Kasus pada validasi dapat berbeda dari peta hasil fit ulang; nilai full_development_rule_positive disimpan terpisah.',
              f"Pada data ini, {summary['C_full_development_rule_differs_from_OOF_case_count']} kasus memiliki keputusan aturan berbeda antara OOF dan fit ulang. G03 gagal FAI>0,02 pada fold 1; kedua piksel lolos aturan akhir FAI>0,003. G07 gagal NDVI>0,4. Perbedaan ini bukan perubahan label.",'',
              '## Ketidakcocokan model C empat kelas','',
              f"Audit utama berisi {len(cases)} ketidakcocokan aturan indeks. Di seluruh sampel pengembangan ada {len(summary['ML_C_disagreements'])} ketidakcocokan C terhadap label sementara. Sebagian dapat bertumpang tindih dengan kasus indeks. Tabel berikut mencegah pencampuran jumlah kesalahan antar tahap.",'',
              '| ID | Label usulan | C OOF | Review | Lon | Lat |', '|---|---:|---:|---:|---:|---:|']
    for c in summary['ML_C_disagreements']:
        lines.append(f"| {c['case_id']} | {c['proposed_label']} | {c['C_oof_predicted']} | {c['C_oof_review_output']} | {c['longitude']:.7f} | {c['latitude']:.7f} |")
    catalog=summary.get('catalog_reference_screening',{})
    lines += ['', '## Kelayakan rujukan','',
              f"Pencarian katalog khusus footprint kasus: status **{catalog.get('status','belum diperbarui')}**, kelengkapan pagination={catalog.get('complete',False)}. Metadata katalog dibaca tanpa mengunggah atau menghubungi pihak lain. Tidak ada label baru yang diterima.",'']
    for item in catalog.get('items',[]):
        p=item.get('properties',{})
        lines.append(f"- Item `{item.get('id')}` ({item.get('collection')}), tanggal `{p.get('datetime')}`, gsd `{p.get('gsd')}`: {item['decision']}. Footprint metadata mencakup {len(item['case_pixels_covered_by_metadata_footprint'])} piksel kasus; cakupan metadata belum membuktikan piksel optik valid.")
    if catalog.get('error'):lines += [f"Akses gagal/belum lengkap: {catalog['error_type']}. Hasil gagal tidak ditafsirkan sebagai tidak adanya citra.",'']
    leads=json.loads((ROOT/'dataset/label_sampel/catatan_sumber_dan_review.json').read_text(encoding='utf-8')).get('independent_reference_screening',{}).get('case_reference_leads',[])
    for lead in leads:
        lines += [f"- [{lead['title']}]({lead['url']}): {lead['finding']} Status: {lead['status']}."]
    lines += ['[Dokumentasi katalog OAM](https://docs.imagery.hotosm.org/usage/using-imagery/). Rincian respons dan pagination disimpan pada [katalog rujukan](katalog_rujukan.json). Pencarian publik umum sebelumnya tetap tercatat di catatan sumber proyek.','',
              '## Keputusan label dan evaluasi akhir','',
              '**FAKTA:** Tidak ada perubahan label, model, threshold, pembagian, skor validasi atau TIFF sumber. Seluruh kolom review_label/reference_source tetap kosong. Peninjauan citra sumber yang sama bukan validasi eksternal.','',
              '**STATUS:** Evaluasi akhir independen belum dapat dijalankan. Label usulan belum final, rujukan uji Saguling/Jatiluhur belum tersedia, dan domain bertanggal belum diterima. Kasus yang dipilih karena kesalahan tidak boleh dipakai untuk mengklaim akurasi seluruh waduk.','',
              'Urutan setelah rujukan tersedia: pastikan tanggal/penyedia dan cakupan valid per lokasi; lakukan penilaian independen per piksel dan rekonsiliasi; pertahankan ambigu bila objek tidak jelas; tentukan sampel evaluasi baru tanpa melihat kesalahan/prediksi; kunci seluruh konfigurasi; nilai precision/recall/F1 gulma, alarm palsu keramba/keruh, serta cakupan dan abstensi dengan penyebut lengkap. Jika rujukan tetap tidak tersedia, kesimpulan akhir dibatasi pada eksperimen eksploratif ini.','',
              'Mengubah label atau memilih parameter berdasarkan kasus audit merupakan pengembangan. Evaluasi akhir kemudian membutuhkan sampel independen yang tidak ikut keputusan tersebut. Keramba tetap ungu tanpa bounding box; kisi pada lembar analisis hanya menunjukkan sampel.','',
              '## Reproduksi dan integritas','',
              '```powershell','python -m scripts.analisis_kesalahan','```','',
              'Gunakan --perbarui-rujukan untuk memperbarui metadata katalog secara daring. Tanpa opsi itu, snapshot katalog yang sama dipakai. Model OOF dihitung ulang di memori dengan konfigurasi yang sudah terkunci, lalu prediksi dan flag dicocokkan dengan hasil tersimpan. Hash sumber, label, model, konfigurasi dan pembagian sebelum/sesudah harus sama. Berkas hasil audit ditimpa di tempat pada pengulangan.','']
    (DEST/'ANALISIS_KESALAHAN.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--perbarui-rujukan',action='store_true');args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True);before=input_fingerprints()
    report=json.loads((OUT/'hasil_validasi_spasial.json').read_text(encoding='utf-8'))
    assert report['configuration']['source_tiff_sha256']==sha(SOURCE)
    assert report['configuration']['label_sha256']==sha(LABELS)
    assert report['revision']['frozen_model_sha256']==sha(OUT/'model_eksploratif.json')
    sr,quality,domain,profile=read_scene(PREFIX)
    x,probabilities,xb=reconstruct_oof(report,sr,quality)
    plots,labels=plot_metadata(profile)
    cases,ml_errors=make_cases(report,sr,quality,domain,profile,x,probabilities,plots)
    rule_metrics=report['revision']['rule_OOF']['learned']
    assert Counter(c['kind'] for c in cases)=={'index_FP_cage':rule_metrics['keramba_fp'],'index_FN_weed':rule_metrics['fn']}
    catalog_path=DEST/'katalog_rujukan.json'
    if args.perbarui_rujukan:catalog=catalog_screen(cases)
    elif catalog_path.exists():catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    else:
        catalog={'status':'not_checked_online','complete':False,'items':[],'accepted_reference_labels':0}
        save(catalog_path,catalog)
    export_cases(cases);draw_sheets(cases,plots,report['revision']['samples'],sr,quality)
    source_metadata=json.loads((ROOT/f'dataset/citra_satelit/{PREFIX}_metadata.json').read_text(encoding='utf-8'))
    summary={'scope':'development error audit on provisional labels, not independent final accuracy','date':'2026-11-19',
             'source_product_id':source_metadata['product_id'],'acquisition_datetime_utc':source_metadata['acquisition_datetime_utc'],
             'case_counts':dict(Counter(c['kind'] for c in cases)),
             'plot_counts':dict(Counter(c['plot_id'] for c in cases)),
             'unique_spatial_groups':sorted({c['spatial_group'] for c in cases}),
             'OOF_C_cage_predictions_in_index_FP':sum(c['C_oof_predicted']==3 for c in cases if c['kind']=='index_FP_cage'),
             'OOF_C_weed_predictions_in_index_FN':sum(c['C_oof_predicted']==2 for c in cases if c['kind']=='index_FN_weed'),
             'cases':cases,'ML_C_disagreements':ml_errors,'catalog_reference_screening':catalog,
             'inputs_before':before,'inputs_after':input_fingerprints(),'audit_code_sha256':sha(Path(__file__)),
             'new_reference_labels_accepted':0,'final_evaluation_ready':False,
             'final_evaluation_blockers':['provisional reference labels','independent test labels absent','dated domain not accepted','error-selected cases are development data'],
             'C_full_development_rule_differs_from_OOF_case_count':sum(c['full_development_rule_positive']!=c['learned_oof_rule_positive'] for c in cases)}
    assert summary['inputs_before']==summary['inputs_after']
    save(DEST/'ringkasan_analisis.json',summary);write_report(summary)
    source_path=ROOT/'dataset/label_sampel/catatan_sumber_dan_review.json'
    source=json.loads(source_path.read_text(encoding='utf-8'))
    source['error_analysis']={'report':'hasil/analisis_kesalahan/ANALISIS_KESALAHAN.md','case_counts':summary['case_counts'],
                             'accepted_new_labels':0,'status':'diagnosis_requires_independent_reference',
                             'catalog_status':catalog['status'],'model_C_distinction':'25 index-positive cage cases are all class3 under C OOF'}
    save(source_path,source)
    manifest_path=ROOT/'hasil/review_tubes/manifest_review.json';manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['error_analysis']=source['error_analysis'];save(manifest_path,manifest)
    from scripts.siapkan_review_tubes import write_report as refresh_main_report
    refresh_main_report()
    print(json.dumps({k:summary[k] for k in ['case_counts','plot_counts','unique_spatial_groups','OOF_C_cage_predictions_in_index_FP','OOF_C_weed_predictions_in_index_FN','final_evaluation_ready']},indent=2))


if __name__=='__main__':main()
