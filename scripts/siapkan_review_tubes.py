"""Buat bahan review manusia. Semua usulan terpisah dari label/domain aktif."""
import json
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image, ImageDraw, ImageFilter

from pipeline_pcd import MultinomialLogisticL2, compute_ndvi_and_fai, extract_features_b, compute_glcm_b8_no_nodata_fill
from scripts.eksperimen_ml_tubes import ROOT, OUT, save, read_scene, COLORS, sha
from scripts.olah_pra_tubes import stretch, font

REVIEW = ROOT / "hasil/review_tubes"


def user_review():
    path=ROOT / "dataset/label_sampel/catatan_sumber_dan_review.json"
    return json.loads(path.read_text(encoding="utf-8")).get("user_review_tubes",{})


def restore_models():
    state = json.loads((OUT / "model_eksploratif.json").read_text(encoding="utf-8"))
    result = {}
    for name, data in state["models"].items():
        model = MultinomialLogisticL2()
        model.mean_,model.std_,model.W_,model.b_ = [np.array(data[k]) for k in ("mean","std","weights","intercept")]
        result[name] = model
    return result, state["quantization_range"]


def erode(mask):
    return np.asarray(Image.fromarray(mask.astype("uint8") * 255).filter(ImageFilter.MinFilter(3))) > 0


def opening(mask):
    image = Image.fromarray(mask.astype("uint8") * 255)
    return np.asarray(image.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))) > 0


def priority_sheet(models, quant):
    prefix="cirata_20250505"
    sr,quality,domain,profile=read_scene(prefix)
    xb,vb=extract_features_b(sr,quality)
    raw=sr.transpose(2,0,1)
    display_valid=np.isfinite(raw).all(axis=0) & (raw!=-9999).all(axis=0)
    displays=[stretch(raw[[2,1,0]],display_valid),stretch(raw[[3,2,1]],display_valid),stretch(raw[[5,4,2]],display_valid)]
    Image.fromarray(displays[0][50:400,950:1200]).resize((500,700),Image.Resampling.NEAREST).save(REVIEW/"review_objek_persegi_timurlaut.png")
    ring=[[757440,9259460],[758640,9259460],[758640,9257240],[757440,9257240],[757440,9259460]]
    geom=transform_geom("EPSG:32748","EPSG:4326",{"type":"Polygon","coordinates":[ring]})
    save(REVIEW/"usulan_objek_lain.geojson",{"type":"FeatureCollection","features":[{"type":"Feature","geometry":geom,
         "properties":{"source_scene":"cirata_20250505","status":"conservative_review_zone_not_verified_object_boundary",
                       "observed":"large repeated rectangular structures","suspected_identity":"floating PV; requires verification",
                       "includes_water_gaps":True,"effects":"99 on provisional map only; no change to CV scores"}}]})
    labels=json.loads((ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson").read_text(encoding="utf-8"))
    canvas=Image.new("RGB",(1500,1240),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((15,10),"REVIEW PIKSEL | USULAN MODEL, BUKAN LABEL TERVERIFIKASI",font=font(22),fill="black")
    draw.text((15,45),"Kolom c1-c5 kiri ke kanan, baris r1-r5 atas ke bawah. Setiap kotak = 10 m.",font=font(16),fill="black")
    tasks=[]
    for row,pid in enumerate(["G02","G04","K01"]):
        feature=next(f for f in labels["features"] if f["properties"]["plot_id"]==pid)
        geom=transform_geom("EPSG:4326",profile["crs"],feature["geometry"])
        mask=rasterize([(geom,1)],out_shape=quality.shape,transform=profile["transform"],dtype="uint8").astype(bool)
        rr,cc=np.where(mask)
        r0,r1,c0,c1=rr.min(),rr.max()+1,cc.min(),cc.max()+1
        assert (r1-r0,c1-c0)==(5,5)
        a,b=int(r0)-10,int(c0)-10
        y=90+row*365
        for k,name in enumerate(["RGB","NIR-R-G","SWIR2-SWIR1-R"]):
            x=15+k*340
            draw.text((x,y),pid+" | "+name,font=font(18),fill="black")
            image=Image.fromarray(displays[k][a:a+25,b:b+25]).resize((300,300),Image.Resampling.NEAREST)
            d=ImageDraw.Draw(image)
            for t in range(6):
                d.line((120+t*12,120,120+t*12,180),fill="yellow",width=1)
                d.line((120,120+t*12,180,120+t*12),fill="yellow",width=1)
            canvas.paste(image,(x,y+30))
        x=1040
        patch=np.s_[r0-2:r1+2,c0-2:c1+2]
        tex,valid=compute_glcm_b8_no_nodata_fill(sr[patch][...,3],vb[patch],*quant)
        base=xb[r0:r1,c0:c1]
        augmented=np.concatenate([base,tex[2:7,2:7]],axis=-1)
        for k,name in enumerate(["B","C"]):
            valid_here=vb[r0:r1,c0:c1] if name=="B" else valid[2:7,2:7]
            values=base if name=="B" else augmented
            pred=np.full((5,5),99,dtype=int)
            prob=np.full((5,5),np.nan)
            if valid_here.any():
                probabilities=models[name].predict_proba(values[valid_here])
                pred[valid_here]=probabilities.argmax(axis=1)
                prob[valid_here]=probabilities.max(axis=1)
            draw.text((x,y+10+k*155),"Usulan "+name+" (r/c 1-5)",font=font(16),fill="black")
            for i in range(5):
                text=" ".join(str(int(v)) if v!=99 else "X" for v in pred[i])
                draw.text((x,y+35+k*155+i*21),f"r{i+1}: "+text,font=font(16),fill="black")
            for i in range(5):
                for j in range(5):
                    xx,yy=rasterio.transform.xy(profile["transform"],int(r0+i),int(c0+j))
                    task=next((t for t in tasks if t["pixel_id"]==f"{pid}_r{i+1}c{j+1}"),None)
                    if task is None:
                        task={"pixel_id":f"{pid}_r{i+1}c{j+1}","plot_id":pid,"row_in_plot":i+1,"col_in_plot":j+1,
                              "x_utm":xx,"y_utm":yy,"crs":str(profile["crs"]),"current_effective_label":99,
                              "inside_OSM_candidate":bool(domain[r0+i,c0+j]),"human_label":None,"reference_source":None,
                              "reference_acquisition_date":None,"status":"awaiting_user_review"}
                        tasks.append(task)
                    task["model_"+name]={"suggested_class":int(pred[i,j]),"max_softmax_uncalibrated":float(prob[i,j])}
    draw.text((15,1200),"0=jernih optik, 1=keruh, 2=alga/gulma, 3=keramba, X=tidak valid. Label aktif tetap 99.",font=font(17),fill="black")
    canvas.save(REVIEW / "review_75piksel_usulan_ml.png")
    save(REVIEW / "review_75piksel.json",{"status":"not_ground_truth", "source":"Sentinel-2 same scene as training, not independent reference",
         "probability_warning":"Softmax maxima are not calibrated correctness probabilities", "user_review":user_review().get('priority_pixels'), "pixels":tasks})


def scene_review(prefix,models,quant):
    sr,quality,domain,profile=read_scene(prefix)
    with rasterio.open(OUT / f"{prefix}_prediksi_eksploratif.tif") as src:
        if src.count>=10 and src.tags().get('model_sha256')!=sha(OUT/'model_eksploratif.json'):
            raise ValueError('Peta dan model berbeda; jalankan eksperimen tanpa --tanpa-peta sebelum membuat review.')
        predictions=src.read([1,2])
        selected=src.read(6) if src.count>=10 else None
        accepted=src.read(8) if src.count>=10 else None
    raw=sr.transpose(2,0,1)
    display_valid=np.isfinite(raw).all(axis=0) & (raw!=-9999).all(axis=0)
    rgb=stretch(raw[[2,1,0]],display_valid)
    numerator=sr[...,1]-sr[...,4]
    denominator=sr[...,1]+sr[...,4]
    ratio_valid=quality & (np.abs(denominator)>1e-6)
    mndwi=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=ratio_valid)
    ndvi,fai,_=compute_ndvi_and_fai(sr[...,2],sr[...,3],sr[...,4])
    vegetation=quality & domain & (ndvi>0) & (fai>0.003)
    cleaned=opening(vegetation) & quality
    water=ratio_valid & (mndwi>0)
    nearby=np.asarray(Image.fromarray(domain.astype("uint8")*255).filter(ImageFilter.MaxFilter(41)))>0
    proposal=quality & nearby & (water | (domain & np.isin(predictions[1],[2,3])))
    revision_state=json.loads((OUT/'model_eksploratif.json').read_text(encoding='utf-8')).get('revision')
    revision_signal=None;revised_green=None;revised_alert=None
    if revision_state and accepted is not None:
        rule=revision_state['learned_rule']
        revision_signal=quality & domain & (ndvi>rule['NDVI_gt']) & (fai>rule['FAI_gt'])
        revised_green=revision_signal & (accepted==2)
        # 255 means no decision, not absence of algae/weeds.
        revised_alert=np.full(quality.shape,255,dtype='uint8')
        decided=quality & domain & (accepted!=99) & ~((accepted==2)&~revision_signal)
        revised_alert[decided]=revised_green[decided].astype('uint8')
    # Pendamping visual, bukan batas final atau reproduksi metode Pu tiga indeks.
    arrays=np.stack([water,vegetation,cleaned,proposal]).astype("uint8")
    names=['MNDWI_gt0_candidate_water','NDVI_gt0_AND_FAI_gt0003_signal','signal_opening3x3','candidate_domain_for_review']
    if revision_signal is not None:
        arrays=np.concatenate([arrays,np.stack([revision_signal.astype('uint8'),((selected==2)&domain&quality).astype('uint8'),revised_alert])])
        names += ['training_learned_NDVI_FAI_signal','selected_C_weed_raw','weed_alert_supported_else255_review']
    arrays[:,~quality]=255
    p=profile.copy();p.update(count=len(names),dtype="uint8",nodata=255,compress="deflate")
    with rasterio.open(REVIEW / f"{prefix}_usulan_pcd.tif","w",**p) as dst:
        dst.write(arrays)
        for i,name in enumerate(names,1):
            dst.set_band_description(i,name)
        dst.update_tags(status="unverified_review_only",not_Pu_reproduction="true",domain_rule="quality & within200mOSM & (MNDWI>0 OR (insideOSM AND C in [2,3]))")
    boundaries=[domain & ~erode(domain),proposal & ~erode(proposal)]
    canvas=Image.new("RGB",(2500 if revised_green is not None else 1500,850),"white");draw=ImageDraw.Draw(canvas)
    draw.text((15,12),prefix+" | BATAS DAN SINYAL PCD UNTUK REVIEW",font=font(23),fill="black")
    titles=["Kuning: OSM kandidat","Cyan: kandidat cakupan untuk review","Hijau lama: dua indeks + opening"]
    if revised_green is not None:
        titles += ['Revisi kandidat: hijau/ungu', 'Mode review C: 99=abu']
    for k,name in enumerate(titles):
        picture=rgb.copy()
        if k<2:
            picture[boundaries[k]]=[255,220,0] if k==0 else [0,255,255]
        elif k==2:
            picture[cleaned]=[45,220,60]
        elif k==3:
            picture[revision_signal & (selected==2)]=[45,220,60]
            picture[(selected==3)&domain&quality]=[185,65,175]
        else:
            shown=accepted.copy();shown[~domain]=99
            picture=COLORS[shown]
        image=Image.fromarray(picture);image.thumbnail((480,710))
        canvas.paste(image,(15+k*495,90));draw.text((15+k*495,55),name,font=font(16),fill="black")
    draw.text((15,780),'Kolom 4 adalah kandidat, bukan label terverifikasi; hijau=aturan latih DAN C mentah gulma, ungu=C mentah keramba. Kolom 5 memperlihatkan piksel yang ditahan untuk review.',font=font(15),fill='black')
    draw.text((15,805),"Usulan cyan berasal dari aturan spektral + prediksi baseline. Belum menjadi garis air final. Keramba tanpa bounding box.",font=font(16),fill="black")
    draw.text((15,830),"Batas asli tidak diubah. OSM: (c) OpenStreetMap contributors, ODbL. Detail sumber band 10/20 m.",font=font(14),fill="black")
    canvas.save(REVIEW / f"{prefix}_review_domain_dan_pcd.png")
    tasks=[]
    if prefix.startswith(("saguling","jatiluhur")):
        rng=np.random.default_rng(42)
        agreed=(predictions[0]==predictions[1]) & domain & quality
        for label in range(4):
            mask=erode(erode(agreed & (predictions[1]==label)))
            rows,cols=np.where(mask)
            selected=[]
            for index in rng.permutation(len(rows)):
                r,c=int(rows[index]),int(cols[index])
                if any((r-a)**2+(c-b)**2<50**2 for a,b in selected):
                    continue
                selected.append((r,c))
                lon,lat=transform_geom(profile["crs"],"EPSG:4326",{"type":"Point","coordinates":rasterio.transform.xy(profile["transform"],r,c)})["coordinates"]
                tasks.append({"type":"Feature","geometry":{"type":"Point","coordinates":[lon,lat]},
                              "properties":{"review_id":f"{prefix}_C{label}_{len(selected)}","suggested_class":label,
                              "human_class":None,"status":"model_proposal_not_reference", "source_date":prefix[-8:],
                              "row":r,"col":c,"reference_source":None,"reference_date":None,
                              "selection":"uniform seeded selection among B/C agreed 5x5 candidate-domain interiors; >=500m within class",
                              "permitted_use":"development/manual feasibility review; not independent evaluation"}})
                feedback=user_review().get("candidate_samples",{})
                if feedback:
                    tasks[-1]["properties"]["user_review"]=feedback
                if len(selected)==2:break
        sheet=Image.new("RGB",(1680,720),"white");d=ImageDraw.Draw(sheet)
        d.text((15,10),prefix+" | CALON SAMPEL UNTUK VERIFIKASI",font=font(22),fill="black")
        d.text((15,42),"Kiri RGB, kanan NIR-R-G. Kontras lokal per petak memperjelas pola; warna antarpetak tidak dapat dibandingkan langsung.",font=font(16),fill="black")
        for i,task in enumerate(tasks):
            props=task["properties"];r,c=props["row"],props["col"]
            x,y=15+(i%4)*420,85+(i//4)*280
            patch=raw[:,r-15:r+16,c-15:c+16]
            pv=quality[r-15:r+16,c-15:c+16]
            for j,bands in enumerate([[2,1,0],[3,2,1]]):
                pic=Image.fromarray(stretch(patch[bands],pv)).resize((190,190),Image.Resampling.NEAREST)
                ImageDraw.Draw(pic).rectangle((91,91,98,98),outline="yellow",width=2)
                sheet.paste(pic,(x+j*200,y+25))
            d.text((x,y),props["review_id"].replace(prefix+"_","Usulan "),font=font(16),fill="black")
        missing=[str(k) for k in range(4) if not any(t["properties"]["suggested_class"]==k for t in tasks)]
        d.text((15,655),"0=jernih optik 1=keruh 2=alga/gulma 3=keramba. Titik kuning=pusat. Usulan belum menjadi label.",font=font(15),fill="black")
        d.text((15,685),"Kelas tanpa calon pada aturan seleksi ini: "+(", ".join(missing) or "tidak ada")+". Perlu pencarian rujukan; model bisa keliru.",font=font(15),fill="black")
        sheet.save(REVIEW / f"{prefix}_calon_sampel.png")
        save(REVIEW / f"{prefix}_calon_sampel.geojson",{"type":"FeatureCollection","features":tasks})
    result={"prefix":prefix,"water_signal_pixels":int(water.sum()),"vegetation_raw_pixels":int(vegetation.sum()),
            "vegetation_opened_pixels":int(cleaned.sum()),"changed_by_opening_pixels":int((vegetation!=cleaned).sum()),
            "proposed_domain_pixels":int(proposal.sum()),"added_vs_OSM_pixels":int((proposal&~domain).sum()),
            "removed_vs_OSM_pixels":int((domain&~proposal).sum()),"proposed_sample_points":len(tasks),
            "proposed_sample_counts":{str(k):sum(t["properties"]["suggested_class"]==k for t in tasks) for k in range(4)},
            "accepted_as_dated_shoreline":False,"class_accuracy":None}
    if revision_signal is not None:
        result['revision']={"learned_rule_thresholds":{"NDVI_gt":rule['NDVI_gt'],"FAI_gt":rule['FAI_gt']},
            "learned_signal_pixels":int(revision_signal.sum()),"raw_C_weed_pixels_in_domain":int(((selected==2)&domain&quality).sum()),
            "candidate_weed_alert_pixels":int((revision_signal&(selected==2)).sum()),
            "supported_weed_alert_pixels":int((revised_alert==1).sum()),"alert_review_pixels_in_domain":int(((revised_alert==255)&domain&quality).sum()),
            "accepted_cage_pixels_in_domain":int(((accepted==3)&domain&quality).sum())}
    return result


def update_reference_metadata():
    path=ROOT / "dataset/label_sampel/catatan_sumber_dan_review.json"
    data=json.loads(path.read_text(encoding="utf-8"))
    pilot=data["exploratory_pilot_cirata_20260622"]
    if "historical_grid" not in pilot:
        pilot["historical_grid"]=pilot.pop("grid")
    with rasterio.open(ROOT / "dataset/citra_satelit/cirata_20260622_multiband.tif") as src:
        pilot["active_scientific_grid"]={"crs":str(src.crs),"height":src.height,"width":src.width,"transform":list(src.transform)[:6],"resolution_m":10}
    pilot["status"]="Two visual readings and historical reconciliation recorded; independent external reference and four-class pixel review pending."
    pilot["reconciliation_policy_status"]="Historical plot-dominance decisions; not accepted as current pixelwise four-class ground truth."
    data["labels_created_semantics"]="labels_created is historical independent-reference count; model review proposals in hasil/review_tubes are not accepted labels."
    data.setdefault("current_scope",{}).update(date="2026-11-19",ML_authorized=True,label_reference_status="provisional; no new independent labels accepted")
    save(path,data)


def write_report():
    result=json.loads((OUT/"hasil_validasi_spasial.json").read_text(encoding="utf-8"))
    tests_path=OUT/"pemeriksaan_ml.json"
    tests=json.loads(tests_path.read_text(encoding="utf-8")) if tests_path.exists() else {}
    if result.get('revision'):
        write_active_report(result,tests,user_review())
        return
    scenario=result["scenarios"]["roi_diagnostic"]
    lines=["# Laporan pelaksanaan tubes", "", "Diperbarui 19 November 2026. Status: eksploratif; menunggu verifikasi pengguna dan rujukan independen.", "",
           "## Model ML yang diterapkan", "",
           "**FAKTA KODE:** Regresi logistik multinomial (softmax) dengan regularisasi L2, implementasi NumPy. Model belajar dari fitur tiap piksel untuk memprediksi kelas 0 jernih optik, 1 keruh, 2 alga/gulma, atau 3 keramba. Kode 99 dikeluarkan dari pelatihan. Rata-rata/simpangan baku dan bobot kelas seimbang dipelajari hanya dari latih. Probabilitas softmax belum dikalibrasi sebagai probabilitas kebenaran.", "",
           "B memakai B2/B3/B4/B8/B11/B12, NDVI dan FAI (8 fitur). C memakai delapan fitur yang sama ditambah contrast, dissimilarity dan homogeneity pasangan horizontal/vertikal B8, serta simpangan baku lokal pada B8 terkuantisasi (12 fitur). Simpangan baku bukan fitur GLCM. Jendela 5x5/50 m, jarak 1 piksel, 16 tingkat; rentang persentil 1-99 dipelajari ulang dari latih setiap bagian.", "",
           "Parameter eksplorasi tetap: lambda=1, solver Newton berperedam dengan Armijo, maksimal 100 iterasi; penghentian gradien 1e-7. Semua model yang dipakai wajib lulus pemeriksaan konvergensi. Metode ini dipilih untuk pembanding yang terukur, belum dinyatakan optimal.", "",
           "Dasar penggunaan klasifikasi multinomial dan regularisasi: [dokumentasi LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). Prinsip preprocessing dari latih: [dokumentasi kebocoran data](https://scikit-learn.org/stable/common_pitfalls.html). Proyek memakai implementasi NumPy, bukan estimator scikit-learn.", "",
           "## Data dan validasi", "",
           "**FAKTA EKSEKUSI:** Label usulan semula 800 piksel. Review 75 piksel ambigu dipertahankan; 725 sisanya belum ground truth final. Skenario ROI lolos 722 piksel pada irisan kualitas/lingkungan B dan C, dengan jumlah kelas 197/200/150/175, dalam 19 kelompok spasial. B dan C dilatih dan dinilai pada piksel bersama yang sama.", "",
           "Empat bagian spasial dibentuk dengan menggabungkan petak dalam sel 1 km dan petak berjarak <=100 m. ID petak lama tidak langsung dianggap blok independen. Jarak minimum pusat piksel latih-validasi aktual berkisar 219,32-490 m. Pengelompokan membatasi kebocoran lokal, belum menjamin independensi lingkungan. Alokasi menyeimbangkan label sementara, tanpa memakai skor atau fitur untuk memilih bagian.", "",
           "Konfigurasi dan pembagian ditulis sebelum skor. Tidak ada pencarian hiperparameter dari skor uji. Catatan label pilihan aturan spektral tetap dipertahankan sebagai bias seleksi. Skor validasi silang ini adalah diagnosis pengembangan, bukan pengujian akhir pada ground truth independen.", "",
           "## Hasil pada label sementara", "",
           "**FAKTA HITUNGAN:** Prediksi tiap piksel berikut berasal dari model yang tidak dilatih pada kelompok spasial piksel tersebut.", "",
           "| Konfigurasi | Precision alga/gulma | Recall alga/gulma | F1 alga/gulma | Macro-F1 empat kelas | Keramba → alga/gulma | Keruh → alga/gulma |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,m in scenario["oof_metrics"].items():
        lines.append(f"| {name} | {m['algae_precision']:.4f} | {m['algae_recall']:.4f} | {m['algae_f1']:.4f} | {m['macro_f1']:.4f} | {m['cage_to_algae_num']}/{m['cage_to_algae_den']} | {m['turbid_to_algae_num']}/{m['turbid_to_algae_den']} |")
    delta=scenario["oof_metrics"]["C"]["algae_f1"]-scenario["oof_metrics"]["B"]["algae_f1"]
    lines += ["", f"Selisih F1 C-B = {delta:.4f}. **ASUMSI:** Tekstur mungkin membantu pemisahan. **PERLU VERIFIKASI:** Apakah selisih bertahan pada label independen serta waduk lain. Skor tinggi pada label pilihan spektral belum membuktikan generalisasi atau keakuratan lapangan. Statistik per kelompok tersedia di JSON; interval keyakinan final tidak diklaim dari label sementara ini.", "",
              "**FAKTA KEGAGALAN DOMAIN:** Memakai OSM kandidat untuk seluruh jendela 5x5 menyisakan 516 piksel bersama: 197 jernih, 1 keruh, 143 gulma, 175 keramba. Satu bagian tidak dapat dilatih empat kelas. Hanya 390 piksel dari bagian yang bisa dilatih memiliki prediksi validasi, tanpa rujukan keruh; macro-F1 empat kelas diberi null. Jangan menyamakan skor parsial ini dengan skenario ROI yang lengkap. Penghalangnya adalah kelayakan domain/sampel, bukan alasan untuk menghapus kelas keruh.", "",
              "## Peta dan demonstrasi PCD untuk review", "",
              "Empat peta disimpan pada tanggal/produk yang sama dengan data. Model peta dilatih ulang pada 722 piksel pengembangan sementara skenario ROI. Prediksi Saguling/Jatiluhur dan Cirata 2026 adalah penerapan model yang sama, belum memiliki akurasi transfer terverifikasi. Peta Cirata 2025 merupakan keluaran model yang dilatih pada pengamatan itu; jangan menghitung akurasinya dari label latih. Gunakan prediksi silang untuk diagnosis pengembangan.", "",
              "TIFF prediksi memiliki empat band: B, C, flag domain OSM, dan flag zona objek lain untuk review. B/C berisi ROI berkualitas agar konflik batas tetap dapat diperiksa; PNG ringkas menampilkan kandidat domain saja. Abu/99 mencakup tidak valid, zona review objek, atau luar domain pada tampilan. Zona pola persegi besar Cirata 2025 diberi 99 sesudah inspeksi visual peta. Zona konservatif ini juga memuat air sela, identitas panel suryanya belum diterima, dan belum merupakan inventaris lengkap objek lain. Tidak mengubah skor validasi atau pemilihan model.", "",
              "MNDWI>0 menghasilkan sinyal air kandidat. NDVI>0 DAN FAI>0,003 dalam OSM menghasilkan demonstrasi sinyal vegetasi, dilanjutkan opening biner kotak 3x3. Opening tidak diterapkan ke kelas ML. Aturan dua indeks ini bukan reproduksi A/Pu dan tidak membedakan vegetasi darat/terapung secara otomatis.", "",
              "Kandidat cakupan per tanggal memakai kualitas ketat, lingkungan OSM 200 m, dan (MNDWI>0 ATAU (di dalam OSM DAN C kelas 2/3)). Aturan awal yang mengizinkan C kelas 2/3 di luar OSM ditinjau karena memasukkan vegetasi darat. Perubahan didasarkan pada pemeriksaan visual, bukan penyetelan skor uji. Aturan pengganti tetap heuristik; gulma di luar OSM yang tidak memiliki sinyal air bisa terlewat. Tidak menggantikan batas genangan aktif. Manifest menyimpan hitungan perubahan dan aturan persis.", "",
              "## Yang perlu pengguna verifikasi", "",
              "1. [Grid usulan 75 piksel](../review_tubes/review_75piksel_usulan_ml.png): G02/G04/K01, baris r1-r5 dan kolom c1-c5. Prediksi B/C bukan label rujukan; 75 label aktif tetap 99. Jika belum dapat dibedakan dari citra ini, pertahankan 99.",
              "2. [Domain/PCD Cirata 2025](../review_tubes/cirata_20250505_review_domain_dan_pcd.png): batas kuning OSM dan cyan kandidat, terutama perairan barat. Tidak perlu menerima seluruh batas sekaligus.",
              "3. [Calon Saguling](../review_tubes/saguling_20250724_calon_sampel.png) dan [calon Jatiluhur](../review_tubes/jatiluhur_20250905_calon_sampel.png): pilihan model untuk pemeriksaan kelayakan, bukan sampel uji independen. Kelas tanpa calon dicatat sebagai kekurangan.",
              "4. [Pola persegi timur laut](../review_tubes/review_objek_persegi_timurlaut.png): identitas dan batas objek memerlukan rujukan; jangan langsung menetapkan keramba atau gulma.", "",
              "**PERLU VERIFIKASI LANJUT:** Rujukan independen bertanggal, subkelas air, vegetasi darat versus terapung, struktur keramba, garis air tiap tanggal, glint dan akurasi antarwaduk. Glint belum dikoreksi. Awan tebal tidak teramati. Kesepakatan visual pada citra yang sama belum menjadi validasi eksternal. Tidak ada klaim keamanan air, toksin, spesies atau prediksi kematian ikan.", "",
              "## Pemeriksaan dan reproduksi", "",
              f"Pemeriksaan ML terbaru: {tests.get('tests_run','belum dijalankan')} tes, status lulus={tests.get('passed',False)}. Meliputi solusi Newton versus gradient descent, residu/loss, standardisasi latih, GLCM eksplisit, kesamaan potongan, label tidak layak, metrik kelas hilang, pembagian spasial, serta integritas peta jika tes peta sudah dijalankan. Audit indeks/grid/mask empat pengamatan dan audit domain/75 piksel dijalankan ulang; bukti tersimpan pada berkas pemeriksaan yang sama.", "",
              "```powershell", "python -m scripts.eksperimen_ml_tubes", "python -m scripts.siapkan_review_tubes", "python -m scripts.periksa_ml_tubes", "```", "",
              "Lingkungan mengikuti README. Berkas konfigurasi menyimpan hash sumber, label, mask dan kode; model JSON menyimpan scaler/koefisien/rentang kuantisasi. Seluruh hasil dijalankan ulang pada nama/lokasi yang sama. Hasil terverifikasi memperbarui berkas acuan; usulan yang menunggu verifikasi tetap ditandai terpisah. Tidak ada penambahan label final secara otomatis.", ""]
    feedback=user_review()
    if feedback:
        lines += ["## Hasil review pengguna 19 November 2026", "",
                  "**FAKTA LAPORAN PENGGUNA:** Gambar petak prioritas dan calon sampel Saguling/Jatiluhur terlalu blur untuk memastikan kelas. Tidak ada label baru yang diterima. Pengguna mengidentifikasi keramba di bagian kiri atas kedua citra Cirata, sebagian berdekatan atau menyatu dengan alga/gulma. Penandaan biru 2026 diperiksa terpisah; geometri perkiraan dan statistik ada dalam manifest. Keterangan area tidak diterapkan sebagai label kelas murni pada seluruh piksel.", "",
                  "**ASUMSI:** Tumpang tindih dapat berasal dari vegetasi yang benar-benar berada di sekitar struktur, piksel campuran, atau respons struktur yang lolos aturan indeks. Belum dapat dipilih satu penyebab dari laporan ini.", "",
                  "**PERLU VERIFIKASI:** Cocokkan lokasi yang ditunjukkan pengguna dengan RGB/NIR/SWIR, peta ML dan rujukan lebih rinci. Hijau demonstrasi dua indeks tidak diterima sebagai label gulma. Jangan menghapus seluruh keramba dari target vegetasi karena gulma di sekitarnya tetap target bila terkonfirmasi. Jangan mengubah mask/ambang berdasarkan dugaan lokasi. Review ini tidak mengesahkan skor atau batas; diperlukan rujukan yang lebih jelas.", ""]
        verification=feedback.get('spatial_verification',{})
        assessment=feedback.get('blue_area',{}).get('user_assessment',{})
        if assessment:
            lines += ["**PENILAIAN PENGGUNA:** Hasil pemeriksaan nomor 2 dinyatakan sementara sudah sesuai. Persetujuan ini berlaku pada penjelasan/pemeriksaan sementara, tidak mengesahkan kelas jernih atau keruh per piksel, batas presisi, maupun akurasi independen. Tidak ada perubahan label/model dari tanggapan ini.", ""]
        if verification:
            regions=verification['scenes']['cirata_20260622']
            lines += ["### Pemeriksaan area biru pada citra 22 Juni 2026", "",
                      "**FAKTA REGISTRASI:** Dua tanda biru jatuh pada area berbeda. Bagian tertutup tanda panel tengah dan oval panel kanan diekstrak terpisah; pinggir dikurangi dua piksel sebagai pilihan review. Ini pemetaan perkiraan screenshot, bukan batas label presisi. Stroke terbuka bagian atas tanda tengah tidak dianggap poligon tertutup. Sumber anotasi dipertahankan di arsip/eksplorasi_citra/cirata_20260622_anotasi_pengguna.png.", "",
                      "| Area perkiraan | Piksel kualitas ketat | Median NDVI | Median FAI | Median MNDWI | Hijau sesudah opening | Prediksi B/C |",
                      "|---|---:|---:|---:|---:|---:|---|"]
            for key,name in [('blue_middle','Tanda panel tengah / kontur putih'),('blue_right','Tanda panel kanan / kontur kuning')]:
                a=regions[key]
                prediction='B/C seluruhnya keruh' if key=='blue_middle' else 'Campuran keruh, gulma, keramba; belum terverifikasi'
                lines.append(f"| {name} | {a['strict_valid_pixels']} | {a['NDVI']['median']:.4f} | {a['FAI']['median']:.6f} | {a['MNDWI']['median']:.4f} | {a['green_after_opening']}/{a['strict_valid_pixels']} | {prediction} |")
            lines += ["", "**INTERPRETASI SEMENTARA:** Area kontur putih lebih konsisten dengan air terbuka daripada tutupan vegetasi kuat pada diagnostik citra ini. Hijau dua indeks di sana adalah kandidat positif palsu yang perlu diperiksa; B/C justru memprediksi keruh, jadi jernih optik belum terverifikasi. Area kontur kuning menunjukkan respons vegetasi lebih kuat dan konteks berpola; tidak cukup bukti untuk menerima seluruhnya sebagai air jernih. SCL, indeks dan prediksi dari citra yang sama bukan rujukan independen.", "",
                      "[Lembar area biru 2026](../review_tubes/cirata_20260622_area_biru_review.png), [perbandingan lokasi sama 2025](../review_tubes/cirata_20250505_area_biru_review.png), dan [konteks keramba barat laut](../review_tubes/cirata_keramba_baratlaut_review.png). Perbandingan lintas tanggal tidak memindahkan label objek otomatis. Tidak ada perubahan model, ambang, mask, label latih atau skor CV berdasarkan audit ini.", ""]
    (OUT/"LAPORAN_TUBES.md").write_text("\n".join(lines),encoding="utf-8")


def write_active_report(result,tests,feedback):
    revision=result['revision'];rule=revision['final_rule']
    lines=['# Laporan pelaksanaan tubes','',
           'Diperbarui 20 November 2026. Revisi pengembangan pada label sementara. Hasil belum menjadi akurasi akhir atau label rujukan independen.','',
           '## Hasil revisi dan keputusan','',
           '**FAKTA:** Pembanding Random Forest telah dilatih dan diuji pada sampel serta empat bagian spasial yang sama. Pemilihan dari Cirata 2025 mempertahankan regresi logistik multinomial L2 untuk B dan C. Model C tidak diganti hanya karena ada model yang lebih kompleks.','',
           f"**FAKTA:** Aturan demonstrasi yang dipelajari dari Cirata 2025 adalah NDVI > {rule['NDVI_gt']:g} DAN FAI > {rule['FAI_gt']:g}. Grid dan kriteria dipilih sebelum perbandingan; angka ini bukan ambang universal. Pada setiap validasi luar, threshold dipelajari ulang hanya dari bagian latih.",'',
           '**FAKTA:** Peta menyimpan prediksi mentah dan keluaran dengan flag review secara terpisah. Skor kelas maksimum <0,70, selisih dua skor terbesar <0,15, fitur di luar envelope latih, atau ketidaksepakatan B/C memberi flag review. Skor tersebut belum dikalibrasi sebagai probabilitas benar. Nilai 99 pada keluaran review tidak dihitung sebagai kelas objek.','',
           '**ASUMSI:** Ambang hasil pengembangan dan flag review dapat membatasi alarm palsu pada kondisi yang belum terwakili. **PERLU VERIFIKASI:** Label independen, generalisasi antarwaduk, gulma lemah yang terlewat, dan cakupan yang hilang. Tidak ada perbaikan akurasi lapangan yang diklaim.','',
           '## Data dan pemilihan model','',
           'Label usulan Cirata 2025 tetap 800 piksel: 75 ambigu dikeluarkan dan 725 belum menjadi ground truth final. Irisan B/C tetap 722 piksel (197 jernih, 200 keruh, 150 gulma, 175 keramba) dalam 19 kelompok spasial. Sampel serta pembagian lama dikunci; tidak ada label baru dari indeks, prediksi, atau persetujuan visual sementara.','',
           'Dua ratus piksel keruh hanya berada dalam dua kelompok spasial. Pemilihan keluarga model dilakukan pada validasi kelompok bagian dalam. Jika satu bagian latih dalam kehilangan kelas, pemilihan tidak dianggap lengkap dan dipakai cadangan LR tetap. Pada hasil ini, bagian luar 0 dan 1 memakai cadangan tersebut. Angka piksel tidak menggantikan jumlah kelompok independen.','',
           'LR: standardisasi dan bobot kelas dari latih saja, lambda=1, solver Newton berperedam. RF: 64 pohon, kedalaman maksimum 6, minimal 5 sampel daun, max_features=sqrt, bobot kelas seimbang dan seed 42. Kuantisasi B8 16 tingkat, persentil 1-99 latih tiap bagian, jendela 5x5/50 m, pasangan horizontal/vertikal jarak satu piksel. Tidak ada parameter yang dipilih dari kasus Cirata 2026 atau hasil Saguling/Jatiluhur.','',
           'B memiliki enam band SR, NDVI dan FAI (8 fitur). C menambah contrast, dissimilarity, homogeneity, dan simpangan baku lokal B8 terkuantisasi (12 fitur); simpangan baku bukan fitur GLCM. Kedua konfigurasi memakai sampel valid bersama.','',
           'Metode mengacu pada [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [validasi tersarang](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) dan [pencegahan kebocoran data](https://scikit-learn.org/stable/common_pitfalls.html). RF dilatih dengan scikit-learn; koefisien LR dan pohon RF disimpan dalam satu model JSON yang dapat dimuat tanpa pickle.','',
           '## Perbandingan pada label sementara','',
           '| Kandidat tetap | Precision gulma | Recall gulma | F1 gulma | Keramba → gulma | Keruh → gulma |',
           '|---|---:|---:|---:|---:|---:|']
    for name,m in revision['candidate_metrics'].items():
        lines.append(f"| {name} | {m['algae_precision']:.4f} | {m['algae_recall']:.4f} | {m['algae_f1']:.4f} | {m['cage_to_algae_num']}/{m['cage_to_algae_den']} | {m['turbid_to_algae_num']}/{m['turbid_to_algae_den']} |")
    lines += ['', 'Angka kandidat tetap membandingkan keluarga model pada bagian luar yang sama. Kinerja prosedur pemilihan tersarang dicatat terpisah di JSON; keluarga terpilih dapat berbeda antarbagian. Label awal dipilih melalui aturan spektral sehingga seluruh skor berpotensi optimistis. Belum ada label evaluasi independen Saguling/Jatiluhur.','',
              '### Demonstrasi dua indeks sebelum morfologi','',
              '| Aturan | Precision | Recall | F1 | Keramba ikut positif | Keruh ikut positif | Gulma terlewat |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key,title in [('old','NDVI>0, FAI>0,003'),('learned','Threshold dipelajari dari latih tiap bagian')]:
        m=revision['rule_OOF'][key]
        lines.append(f"| {title} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['keramba_fp']}/{m['keramba_support']} | {m['keruh_fp']}/{m['keruh_support']} | {m['fn']}/150 |")
    lines += ['', 'Peningkatan aturan indeks dibayar dengan tutupan target yang terlewat. Angka ini menghitung klasifikasi biner pada sampel sementara sebelum morfologi; jangan menyamakannya dengan hitungan luas peta atau akurasi empat kelas. Aturan ini merupakan adaptasi proyek, bukan reproduksi A/Pu tiga indeks.','',
              '### Keluaran yang memerlukan review','',
              '| Konfigurasi terpilih tersarang | Cakupan diterima | Recall gulma terhadap seluruh rujukan sementara | Gulma berstatus review |',
              '|---|---:|---:|---:|']
    for name,m in revision['selective_metrics'].items():
        lines.append(f"| {name} | {m['accepted_pixels']}/{m['all_pixels']} ({100*m['coverage']:.1f}%) | {m['algae_recall_all_reference']:.4f} | {m['algae_abstained']}/150 |")
    lines += ['', 'Recall pada tabel ini tetap menggunakan seluruh piksel gulma rujukan sementara, termasuk yang ditahan untuk review. Metrik pada bagian diterima saja ada di JSON dan tidak boleh dipakai menyembunyikan kehilangan cakupan. Banyak area menjadi ambigu; keluaran ini belum siap disebut peta final.','',
              '## Domain, tampilan dan penyimpanan','',
              'Domain OSM belum merupakan batas genangan bertanggal. Pada skenario jendela penuh di dalam domain, hanya satu piksel keruh tersisa; satu bagian tidak dapat dilatih empat kelas. Skenario tersebut tetap diagnosis kegagalan domain dan tidak dipakai memilih model utama.','',
              'Model peta dilatih ulang pada 722 piksel Cirata 2025 sementara, kemudian konfigurasi/model dikunci sebelum penerapan pada pengamatan lain. Cirata 2026 sudah menjadi kasus diagnosis yang diketahui; bukan pengujian akhir buta. Tidak ada klaim akurasi transfer.','',
              'Satu TIFF prediksi per pengamatan diperbarui di tempat: band 1-2 baseline LR B/C, 3 flag OSM, 4 zona objek lain, 5-6 kandidat model terpilih B/C, 7-8 prediksi yang lolos flag review, 9-10 bit alasan review B/C. Bit 1=skor rendah, 2=selisih rendah, 4=di luar envelope latih, 8=B/C berbeda, 16=zona objek lain, 32=masukan/lingkungan tidak valid. Flag bukan jaminan mendeteksi semua kesalahan.','',
              'Keramba ditampilkan ungu, gulma hijau, jernih optik biru dan keruh cokelat; 99 abu. Tidak ada bounding box keramba. Zona pola persegi besar Cirata 2025 tetap flag konservatif untuk review; mencakup air sela dan belum menjadi delineasi panel surya terverifikasi.','',
              'TIFF PCD mempertahankan empat band diagnosis lama dan menambah band 5 aturan terpelajar, 6 kandidat gulma model C mentah, 7 alarm gulma yang didukung model C dan aturan. Nilai 255 pada band alarm berarti review/tidak teramati, bukan ketiadaan gulma. Konflik model positif gulma tetapi aturan tidak terpenuhi ditahan untuk review. Morfologi lama tetap pembanding dan tidak mengubah kelas ML.','',
              'Batas usulan cyan tetap diagnosis kartografis dengan aturan lama yang tercatat, tidak diam-diam diubah agar mengikuti prediksi baru. Gambar domain/PCD sekarang membandingkan sinyal lama, kandidat revisi, dan peta dengan review secara terpisah. Overlay kandidat memakai aturan latih DAN model C mentah gulma, serta ungu untuk model C mentah keramba. Kandidat ini dapat salah; kolom review memperlihatkan kehilangan cakupan. Bagian tidak diwarnai bukan bukti bebas gulma.','',
              '## Review manusia dan rujukan','',
              'Pengguna belum dapat memastikan 75 piksel prioritas dan calon sampel waduk lain karena blur. Area barat laut Cirata diidentifikasi pengguna sebagai keramba dengan sebagian campuran gulma. Ini keterangan area, belum label murni setiap piksel. Hasil pemeriksaan area biru diterima sementara, bukan pengesahan kelas jernih/keruh.','']
    screening=json.loads((ROOT/'dataset/label_sampel/catatan_sumber_dan_review.json').read_text(encoding='utf-8')).get('independent_reference_screening',{}).get('latest_review',{})
    if screening:
        lines += ['Pencarian rujukan publik terbaru belum menghasilkan rujukan berpeta/tanggal sesuai yang diterima sebagai label baru. Ini batas hasil pencarian yang dilakukan, bukan pernyataan bahwa data tersebut tidak ada.','']
        for source in screening.get('sources',[]):
            lines.append(f"- [{source['title']}]({source['url']}): {source['finding']} Status: {source['decision']}.")
        lines.append('')
    verification=feedback.get('spatial_verification',{})
    if verification:
        lines += ['### Kasus area biru 2026','',
                  'Dua tanda screenshot dipetakan secara perkiraan dan bukan area yang sama. Kontur putih adalah bagian tertutup tanda panel tengah; kuning adalah oval panel kanan. Data 2025 pada footprint sama hanya perbandingan, tidak memindahkan label lintas tanggal.','',
                  '| Area | Piksel ketat | Hijau lama sesudah opening | Sinyal threshold latih | Alarm revisi positif | Alarm review/tidak pasti |',
                  '|---|---:|---:|---:|---:|---:|']
        for key,name in [('blue_middle','Kontur putih'),('blue_right','Kontur kuning')]:
            a=verification['scenes']['cirata_20260622'][key];new=a.get('revision',{})
            lines.append(f"| {name} | {a['strict_valid_pixels']} | {a['green_after_opening']} | {new.get('learned_signal_pixels','belum dihitung')} | {new.get('supported_weed_alert_pixels','belum dihitung')} | {new.get('alert_review_pixels','belum dihitung')} |")
        lines += ['', '**ASUMSI:** Kontur putih lebih konsisten dengan air terbuka dan penanda lama merupakan kandidat positif palsu. **PERLU VERIFIKASI:** Jernih versus keruh; raw B/C lama memprediksi keruh. Mengurangi hijau tidak membuktikan air jernih, keselamatan air atau kebenaran model. Kontur kuning memiliki respons vegetasi lebih kuat dan konteks berpola sehingga tidak diterima seluruhnya sebagai air jernih.','']
    lines += ['Bahan visual: [peta perbandingan Cirata 2025](cirata_20250505_perbandingan_B_C.png), [domain/PCD Cirata 2026](../review_tubes/cirata_20260622_review_domain_dan_pcd.png), [area biru](../review_tubes/cirata_20260622_area_biru_review.png), dan [konteks keramba](../review_tubes/cirata_keramba_baratlaut_review.png).','',
              '## Verifikasi dan reproduksi','',
              f"Pemeriksaan ML terbaru: {tests.get('tests_run','belum dijalankan')} tes, lulus={tests.get('passed',False)}. Pemeriksaan numerik, serialisasi RF, kebocoran pembagian/kuantisasi, abstensi, metadata peta, label ambigu dan pembandingan pada sampel sama merupakan pemeriksaan implementasi, bukan validasi identitas objek.",'',
              '```powershell','python -m scripts.eksperimen_ml_tubes','python -m scripts.siapkan_review_tubes','python -m scripts.verifikasi_area_pengguna','python -m scripts.periksa_ml_tubes','```','',
              'Lingkungan Python 3.12 mengikuti requirements.txt dan README. Sumber, label dan konfigurasi dikaitkan dengan hash. Model, laporan, peta dan metadata diperbarui pada berkas acuan yang sama. Label ambigu tidak dipromosikan otomatis; tidak ada pengunduhan ulang TIFF masukan.','',
              '**PERLU VERIFIKASI LANJUT:** Domain bertanggal, rujukan resolusi lebih tinggi yang sesuai waktu/lokasi, kelas keruh/jernih, campuran keramba–gulma, kondisi glint, akurasi independen dan keterwakilan kelompok. Awan tebal tetap tidak teramati. Tidak ada klaim spesies, toksin, keamanan air atau prediksi kematian ikan.','']
    error_path=ROOT/'hasil/analisis_kesalahan/ringkasan_analisis.json'
    if error_path.exists():
        error=json.loads(error_path.read_text(encoding='utf-8'))
        current=error.get('inputs_after',{}).get('hasil/ml_tubes/hasil_validasi_spasial.json')==sha(OUT/'hasil_validasi_spasial.json')
        lines += ['## Analisis kasus per piksel','']
        if current:
            lines += [f"**FAKTA:** Audit aturan indeks mencakup {error['case_counts'].get('index_FP_cage',0)} piksel keramba dan {error['case_counts'].get('index_FN_weed',0)} piksel gulma. C OOF tetap menghasilkan kelas keramba pada {error['OOF_C_cage_predictions_in_index_FP']} kasus indeks keramba dan gulma pada {error['OOF_C_weed_predictions_in_index_FN']} kasus indeks gulma. Dengan demikian, ketidakcocokan indeks bukan jumlah kesalahan ML yang sama.",'',
                      'Lembar konteks, koordinat, nilai indeks, threshold fold dan skor OOF tersimpan dalam [analisis kesalahan](../analisis_kesalahan/ANALISIS_KESALAHAN.md). CSV dan GeoJSON berisi 30 footprint piksel untuk diagnosis, bukan label final atau 30 objek keramba. Tidak ada perubahan pada model/label dari audit ini.','']
        else:
            lines += ['Audit kasus tersedia tetapi fingerprint hasil validasinya berbeda. Jalankan kembali scripts.analisis_kesalahan sebelum memakai hitungannya.','']
    manual_path=REVIEW/'ringkasan_anotasi_manual.json'
    if manual_path.exists():
        manual=json.loads(manual_path.read_text(encoding='utf-8'))
        lines += ['## Anotasi visual manual','',
                  f"**FAKTA:** {manual['annotation_count']} area contoh Cirata 5 Mei 2025 telah didigitasi secara visual dari RGB/NIR/SWIR sumber. Jumlah piksel terpilih {manual['selected_pixel_count']}; model dan label aktif tidak diubah. Review pengguna dicatat terpisah; anotasi tidak berasal dari keluaran indeks/ML dan bukan validasi eksternal.",'',
                  'Gambar asli dan anotasi berwarna tersedia dalam [lembar anotasi manual](../review_tubes/ANOTASI_MANUAL.md). Area di luar geometri belum dilabeli; 99 berarti ambigu/objek lain, 255 pada mask berarti belum dilabeli. Peninjau telah melihat riwayat label/peta proyek, sehingga tidak diklaim sebagai penilaian buta.','']
        if manual.get('reviewed_annotation_count',0):
            lines += [f"Tanggapan pengguna tercatat pada {manual['reviewed_annotation_count']} area; pengguna menyebut kelas pada {manual.get('class_confirmed_annotation_count',0)} area. Label visual diterima: {', '.join(manual.get('accepted_annotation_ids',[])) or 'belum ada'}. Penilaian yang masih ditahan untuk rekonsiliasi: {', '.join(manual.get('pending_interpretation_annotation_ids',[])) or 'tidak ada'}. M03/M04 belum terkonfirmasi. Rincian alasan ada pada lembar manual; penyebutan kelas oleh pengguna tidak otomatis menetapkan kelas murni setiap piksel.",'']
            if manual.get('user_confirmed_other_object_ids'):
                lines += [f"Identitas objek lain yang dikonfirmasi pengguna: {', '.join(manual['user_confirmed_other_object_ids'])}. M10 telah dikonfirmasi sebagai PLTS dan tetap dikeluarkan dari empat kelas dengan kode 99; bukan sampel keramba.",'']
        if manual.get('last_visual_review_date')=='2026-11-20':
            identity='M10 dikonfirmasi pengguna sebagai PLTS terapung, selaras dengan bentuk, skala dan konteks sumber resmi.' if 'M10' in manual.get('user_confirmed_other_object_ids',[]) else 'M10 sangat kuat mengarah pada PLTS terapung berdasarkan 13 bidang besar, skala fisik dan konteks sumber resmi.'
            lines += ['Peninjauan ulang 20 November dan penegasan pengguna menerima M09 sebagai kelas operasional area keramba (3), dengan catatan campuran struktur/air/vegetasi pada piksel. '+identity+' M10 dikeluarkan dari empat kelas sebagai objek lain (99). M03/M04 ditahan sebagai 99: warna pucat belum memisahkan kekeruhan dari pengaruh dasar dangkal; perbandingan dua tanggal dan studi batimetri tidak menyediakan konfirmasi pada lokasi/waktu tersebut. Statistik band mendukung interpretasi setelah digitasi, bukan threshold label. Bukti dan batas kesimpulan tersedia di lembar manual.','']
    (OUT/'LAPORAN_TUBES.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    REVIEW.mkdir(parents=True,exist_ok=True)
    labels=ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"
    before=sha(labels)
    models,quant=restore_models()
    priority_sheet(models,quant)
    results=[]
    for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
        prefix=path.name.removesuffix("_multiband.tif")
        print("Review",prefix,flush=True)
        results.append(scene_review(prefix,models,quant))
    update_reference_metadata()
    assert sha(labels)==before,"Label aktif tidak boleh berubah saat penyiapan review."
    model=json.loads((OUT/'model_eksploratif.json').read_text(encoding='utf-8'))
    revision=model.get('revision',{})
    save(REVIEW / "manifest_review.json",{"status":"awaiting_clearer_reference" if user_review() else "awaiting_user_verification", "user_review":user_review(), "active_labels_sha256_unchanged":before,
         "rules":{"water":"MNDWI=(B3-B11)/(B3+B11)>0", "vegetation":"insideOSM AND NDVI>0 AND FAI>0.003; two-index project demonstration, not Pu A",
                  "morphology":"3x3 square binary opening; not applied to four-class ML map", "domain":"quality AND within200mOSM AND (MNDWI>0 OR (insideOSM AND C in [2,3])); heuristic only"},
         "revision":{"learned_rule":revision.get('learned_rule'),"review_policy":revision.get('policy'),
                     "map_bands":"1-2 baseline LR, 3 OSM, 4 other zone, 5-6 selected raw B/C, 7-8 selected accepted B/C, 9-10 review bits",
                     "PCD_bands":"1-4 original diagnostics, 5 learned rule, 6 selected C raw weed, 7 supported alert; 255=review/no observation",
                     "render_cages":"purple, no bounding boxes"},
         "not_verified":["dated shoreline","four-class labels","glint","independent transfer accuracy"], "scenes":results})
    write_report()


if __name__=="__main__":main()
