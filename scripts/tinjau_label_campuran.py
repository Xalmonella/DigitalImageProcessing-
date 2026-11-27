"""Lembar peninjauan georeferensi dan pencatatan ketidakpastian per piksel.

Tidak membuat label biologis dari threshold indeks. Identitas usulan dan
konfirmasi pengguna pada petak tetap dipertahankan sebagai riwayat sumber.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image, ImageDraw

from scripts.olah_pra_tubes import ROOT, save_json, stretch, font, refresh_sample_index_attributes
from scripts.domain_waduk import load_boundary, domain_on_grid

PRIORITY = {
    "G02": "Vegetasi/air pada tepian; vegetasi darat versus terapung belum dapat dipastikan per piksel.",
    "G04": "Transisi vegetasi dan perairan barat; di luar kandidat batas, asal tutupan belum pasti.",
    "K01": "Campuran air, vegetasi dan konteks struktur; identitas keramba pada setiap piksel belum terkonfirmasi.",
}


def label_identity(labels):
    values = [{"geometry": f["geometry"], "plot_id": f["properties"].get("plot_id"),
               "class_id": f["properties"].get("class_id"),
               "consensus_label": f["properties"].get("consensus_label")}
              for f in labels["features"]]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def make_review_sheets(labels, source, domains, prefix, output_name, priorities=False):
    data = source.read()
    valid = np.all(np.isfinite(data[:6]) & (data[:6] != -9999), axis=0)
    rgb = stretch(data[[2, 1, 0]], valid)
    nir = stretch(data[[3, 2, 1]], valid)
    swir = stretch(data[[5, 4, 2]], valid)
    columns, tile_w, tile_h = 4, 410, 310
    n = len(labels["features"])
    canvas = Image.new("RGB", (columns * tile_w, 110 + ((n+columns-1)//columns) * tile_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 12), f"{prefix} | RGB dan NIR false color | konteks 410 m", fill="black", font=font(23))
    draw.text((15, 48), "Kotak kuning = petak; kiri RGB, kanan NIR. Label masih sementara.", fill="black", font=font(18))
    priority_canvas = Image.new("RGB", (1440, 1500), "white")
    pd = ImageDraw.Draw(priority_canvas)
    for i, feature in enumerate(labels["features"]):
        props = feature["properties"]
        pid = props.get("plot_id", props.get("sample_id"))
        geom = transform_geom("EPSG:4326", source.crs, feature["geometry"])
        pixels = rasterize([(geom, 1)], out_shape=source.shape, transform=source.transform,
                           dtype="uint8").astype(bool)
        rr, cc = np.where(pixels)
        r0, r1, c0, c1 = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
        r, c = (r0+r1)//2, (c0+c1)//2
        x, y = (i % columns) * tile_w + 10, 95 + (i // columns) * tile_h
        caption = f"{pid} | usulan {props.get('class_id', props.get('consensus_label', '?'))}"
        draw.text((x, y), caption, fill="black", font=font(17))
        draw.text((x, y+24), f"grid kini baris {r0}-{r1}, kolom {c0}-{c1}", fill="black", font=font(14))
        for k, image_array in enumerate((rgb, nir)):
            image = Image.fromarray(image_array[r-20:r+21, c-20:c+21]).resize((195, 195), Image.Resampling.NEAREST)
            d = ImageDraw.Draw(image)
            d.rectangle(((c0-(c-20))*195/41, (r0-(r-20))*195/41,
                         (c1+1-(c-20))*195/41, (r1+1-(r-20))*195/41), outline="yellow", width=1)
            canvas.paste(image, (x + k*200, y+50))
        draw.text((x, y+251), "99/ambigu pada review" if pid in PRIORITY else "Usulan petak; belum label uji independen", fill="black", font=font(14))
        if priorities and pid in PRIORITY:
            j = list(PRIORITY).index(pid)
            for k, (name, image_array) in enumerate((("RGB", rgb), ("NIR-R-G", nir), ("SWIR2-SWIR1-R", swir))):
                cx, cy = 15+k*480, j*495+45
                pd.text((cx, j*495+10), f"{pid} {name} | grid kuning 5 x 5", fill="black", font=font(21))
                image = Image.fromarray(image_array[r-20:r+21, c-20:c+21]).resize((410, 410), Image.Resampling.NEAREST)
                d = ImageDraw.Draw(image)
                for dy in range(r0, r1+2):
                    yy=(dy-(r-20))*10
                    d.line(((c0-(c-20))*10,yy,(c1+1-(c-20))*10,yy),fill="yellow")
                for dx in range(c0,c1+2):
                    xx=(dx-(c-20))*10
                    d.line((xx,(r0-(r-20))*10,xx,(r1+1-(r-20))*10),fill="yellow")
                priority_canvas.paste(image,(cx,cy))
            pd.text((15,j*495+460), PRIORITY[pid], fill="black", font=font(15))
    out = ROOT / "hasil/inspeksi_sampel"
    canvas.save(out / output_name)
    if priorities:
        priority_canvas.save(out / f"{prefix}_prioritas_campuran.png")
        # Peta lokasi memakai geometri, tidak memakai koordinat piksel lama.
        overview = rgb.copy()
        edge = domains[2].astype(bool)
        overview[edge] = [255, 210, 0]
        overview = Image.fromarray(overview)
        d = ImageDraw.Draw(overview)
        conflict_rows, conflict_cols = [], []
        for f in labels["features"]:
            geom = transform_geom("EPSG:4326", source.crs, f["geometry"])
            inside = rasterize([(geom,1)],out_shape=source.shape,transform=source.transform,dtype="uint8").astype(bool)
            rr,cc=np.where(inside); r,c=int(np.mean(rr)),int(np.mean(cc))
            d.rectangle((c-3,r-3,c+3,r+3),outline="white")
            d.text((c+5,r-4),f["properties"]["plot_id"],fill="white",font=font(13))
            if f["properties"]["plot_id"].startswith("T") or f["properties"]["plot_id"] == "G04":
                conflict_rows.extend(rr.tolist())
                conflict_cols.extend(cc.tolist())
        attribution="Batas: © OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright"
        d.rectangle((0,source.height-27,source.width,source.height),fill="black")
        d.text((8,source.height-23),attribution,fill="white",font=font(14))
        overview.save(out / f"{prefix}_lokasi_32petak.png")
        left=max(min(conflict_cols)-90,0); right=min(max(conflict_cols)+90,source.width)
        top=max(min(conflict_rows)-90,0); bottom=min(max(conflict_rows)+90,source.height)
        crop=overview.crop((left,top,right,bottom))
        crop=crop.resize((crop.width*3,crop.height*3),Image.Resampling.NEAREST)
        framed=Image.new("RGB",(crop.width,crop.height+35),"black")
        framed.paste(crop,(0,0))
        ImageDraw.Draw(framed).text((8,crop.height+7),attribution,fill="white",font=font(12))
        framed.save(out / f"{prefix}_konflik_batas.png")


def main():
    path = ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"
    labels = json.loads(path.read_text(encoding="utf-8"))
    before = label_identity(labels)
    labels["mixed_label_policy"] = {
        "decision_source": "User selected pixel-wise separation; unresolved portions ambiguous",
        "decision_date": "2026-11-13", "unit": "10 m analysis pixel",
        "rule": "Pisahkan kelas yang dapat dirujuk per piksel; jika belum dapat dipastikan gunakan 99.",
        "cage_with_vegetation": "Bagian gulma tetap target 2 bila terkonfirmasi; tidak otomatis digabung sebagai keramba.",
        "threshold_use": "Indeks tidak dipakai untuk menghasilkan label rujukan.",
        "grid_limit": "Resampling/pembesaran tampilan tidak memisahkan objek yang lebih kecil dari detail sensor."}
    labels["dataset_readiness"] = {"ready_for_final_evaluation": False,
                                   "reason": "Domain/tanggal rujukan, konflik tepian dan label campuran belum tuntas."}
    with rasterio.open(ROOT / "dataset/citra_satelit/cirata_20250505_multiband.tif") as src:
        domains,_ = domain_on_grid(load_boundary("Cirata"),src)
        reviews=[]
        for feature in labels["features"]:
            props=feature["properties"]
            pid=props["plot_id"]
            if pid not in PRIORITY:
                continue
            geom=transform_geom("EPSG:4326",src.crs,feature["geometry"])
            inside=rasterize([(geom,1)],out_shape=src.shape,transform=src.transform,dtype="uint8").astype(bool)
            rr,cc=np.where(inside)
            existing_review=props.get("pixel_review",{})
            existing_pixels={(p["x_utm"],p["y_utm"]):p for p in existing_review.get("pixels",[])}
            pixels=[]
            for r,c in zip(rr.tolist(),cc.tolist()):
                x,y=src.xy(r,c)
                entry={"row":r,"col":c,"x_utm":x,"y_utm":y,
                               "review_class_id":99,"status":"ambiguous_at_four_class_level",
                               "inside_candidate_domain":bool(domains[0,r,c]),
                               "boundary_flag":bool(domains[2,r,c])}
                if (x,y) in existing_pixels:
                    # Pertahankan hasil peninjauan yang lebih baru. Perubahan
                    # grid hanya memperbarui baris/kolom dan flag domain.
                    old=existing_pixels[x,y]
                    entry.update({k:v for k,v in old.items()
                                  if k not in ("row","col","inside_candidate_domain","boundary_flag")})
                pixels.append(entry)
            defaults={"reviewer":"AI visual audit, existing labels visible",
                                   "date":"2026-11-13","crs":"EPSG:32748",
                                   "source":"Same-date Sentinel-2 RGB/NIR/SWIR; no new independent ground truth",
                                   "status":"ambiguous_pending_reference","reason":PRIORITY[pid],
                                   "pixels":pixels}
            defaults.update({k:v for k,v in existing_review.items() if k!="pixels"})
            props["pixel_review"]=defaults
            n_ambiguous=sum(p["review_class_id"]==99 for p in pixels)
            reviews.append({"plot_id":pid,"pixels_reviewed":len(pixels),"ambiguous_pixels":n_ambiguous,
                            "reason":PRIORITY[pid]})
        assert label_identity(labels)==before
        save_json(path,labels)
        make_review_sheets(labels,src,domains,"cirata_20250505","cirata_20250505_review_32petak.png",priorities=True)
    other=ROOT / "dataset/label_sampel/cirata_20260622_label_percontohan_16petak.geojson"
    other_labels=json.loads(other.read_text(encoding="utf-8"))
    with rasterio.open(ROOT / "dataset/citra_satelit/cirata_20260622_multiband.tif") as src:
        domains,_=domain_on_grid(load_boundary("Cirata"),src)
        make_review_sheets(other_labels,src,domains,"cirata_20260622","cirata_20260622_review_16petak.png")
    refresh_sample_index_attributes()
    save_json(ROOT / "hasil/pemeriksaan_data/peninjauan_label_campuran.json",
              {"policy":"pixelwise_where_supported_else_99", "original_class_geometry_sha256":before,
               "n_proposed_plots":32,"n_proposed_pixels":800,
               "n_priority_plots":3,"n_pixels_held_ambiguous":sum(r["ambiguous_pixels"] for r in reviews),
               "new_confirmed_four_class_pixels":0,"reviews":reviews,
               "note":"Status ambigu mencerminkan bukti saat ini. Tidak membuktikan identitas kelas usulan pasti salah."})
    print("Review diperbarui. 75 piksel prioritas ambigu; identitas usulan dan geometri petak tetap sama.")


if __name__ == "__main__":
    main()
