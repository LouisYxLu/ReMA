"""Sensor input is separate from the optional annotation reader."""
import csv,json
from pathlib import Path
import numpy as np

def sensors(folder):
    folder=Path(folder);meta=json.loads((folder/"metadata.json").read_text())
    rows={}
    for kind,name in [("video","visual.csv"),("ais","ais.csv")]:
        with (folder/"csv"/name).open(newline="",encoding="utf-8-sig") as f:
            rows[kind]=list(csv.DictReader(f))
    vi=list(dict.fromkeys(r["VideoID"] for r in rows["video"]))
    ai=list(dict.fromkeys(r["MMSI"] for r in rows["ais"]))
    start=np.datetime64(meta["start"],"ns");T=meta["frames"]
    inp=dict(times=start+np.arange(T)*np.timedelta64(5,"s"),
             video_xy=np.full((T,len(vi),2),np.nan),video_size=np.full((T,len(vi),2),np.nan),
             video_mask=np.zeros((T,len(vi)),bool),ais_xy=np.full((T,len(ai),2),np.nan),
             ais_speed=np.full((T,len(ai)),np.nan),ais_cog=np.full((T,len(ai)),np.nan),
             ais_mask=np.zeros((T,len(ai)),bool))
    for kind,ids,key in [("video",vi,"VideoID"),("ais",ai,"MMSI")]:
        index={s:i for i,s in enumerate(ids)}
        for row in rows[kind]:
            delta=(np.datetime64(row["Time"],"ns")-start)/np.timedelta64(1,"s")
            t=int(delta//5);i=index[row[key]]
            if delta!=t*5 or not 0<=t<T or inp[kind+"_mask"][t,i]:
                raise ValueError("Duplicate or off-grid observation")
            inp[kind+"_mask"][t,i]=True
            if kind=="video":
                v=[float(row[k]) for k in ["CenterX","CenterY","Width","Height"]]
                inp["video_xy"][t,i]=v[:2];inp["video_size"][t,i]=v[2:]
            else:
                inp["ais_xy"][t,i]=[float(row[k]) for k in ["East_m","North_m"]]
                for dst,src in [("ais_speed","Speed_mps"),("ais_cog","Course_deg")]:
                    inp[dst][t,i]=float(row[src]) if row[src] else np.nan
    return inp,vi,ai,meta

def reference(folder,visual_ids,ais_ids):
    folder=Path(folder);meta=json.loads((folder/"metadata.json").read_text())
    g=np.full((meta["frames"],len(visual_ids)),-2,np.int32);mask=np.zeros_like(g,bool)
    v={x:i for i,x in enumerate(visual_ids)};a={x:i for i,x in enumerate(ais_ids)}
    start=np.datetime64(meta["start"],"ns")
    with (folder/"csv/fusion.csv").open(newline="",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            t=int((np.datetime64(row["Time"],"ns")-start)/np.timedelta64(5,"s"));i=v[row["VideoID"]]
            if row["Include"]=="1":
                mask[t,i]=True;g[t,i]=a[row["MMSI"]] if row["MMSI"] else -1
    return g,mask
