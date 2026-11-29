"""Offline labels are read only after inference outputs have been saved."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from io_data import sensors,reference

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT/"results")
    ap.add_argument("--data-root",type=Path,default=ROOT/"data")
    ap.add_argument("--split",choices=["Primary","R01","R02","R03","R04","R05"],default="Primary")
    a=ap.parse_args();rows=[];sums={k:0 for k in ["positive","null","accepted","correct","wrong_identity","blank_link","persistent_transitions","identity_switches"]}
    repeated=a.split!="Primary"
    names=json.loads((ROOT/"reproduction"/a.split/"config.json").read_text())["targets"] if repeated else list(json.loads((ROOT/"configs/sequences.json").read_text()))
    if repeated:a.output=a.output/a.split
    for name in names:
        folder=a.output/name
        if not (folder/"predictions.npz").exists():continue
        inp,vi,ai,meta=sensors(a.data_root/name);g,mask=reference(a.data_root/name,vi,ai)
        pred=np.load(folder/"predictions.npz")["ReMA"]
        pos=mask&(g>=0);null=mask&(g==-1);accepted=mask&(pred>=0)
        fields=dict(positive=int(pos.sum()),null=int(null.sum()),accepted=int(accepted.sum()),
                    correct=int((pos&(pred==g)).sum()),wrong_identity=int((pos&(pred>=0)&(pred!=g)).sum()),
                    blank_link=int((null&(pred>=0)).sum()))
        scale=np.array([meta["image_width"],meta["image_height"]])
        jump=np.linalg.norm((inp["video_xy"][1:]-inp["video_xy"][:-1])/scale,axis=-1)
        steady=mask[1:]&mask[:-1]&(g[1:]>=0)&(g[1:]==g[:-1])&np.isfinite(jump)&(jump<=.25)
        fields["persistent_transitions"]=int(steady.sum())
        fields["identity_switches"]=int((steady&(pred[:-1]>=0)&(pred[1:]>=0)&(pred[:-1]!=pred[1:])).sum())
        row=dict(sequence=name,platform=meta["platform"],**fields)
        row["f1"]=200*fields["correct"]/max(1,fields["positive"]+fields["accepted"]);rows.append(row)
        for k in sums:sums[k]+=fields[k]
    if not rows:ap.error("No saved predictions; run python main.py first")
    summary=dict(sequences=len(rows),**sums,f1=200*sums["correct"]/max(1,sums["positive"]+sums["accepted"]),
                 far=100*sums["blank_link"]/max(1,sums["null"]))
    by_platform={}
    for platform in sorted({r["platform"] for r in rows}):
        c={k:sum(r[k] for r in rows if r["platform"]==platform)for k in sums}
        c["f1"]=200*c["correct"]/max(1,c["positive"]+c["accepted"])
        c["far"]=100*c["blank_link"]/max(1,c["null"])
        by_platform[platform]=c
    summary["by_platform"]=by_platform
    starts=[json.loads((a.output/r["sequence"]/"startup.json").read_text()).get("first_output_seconds")for r in rows]
    finite=[v for v in starts if v is not None]
    summary["initialized_sequences"]=len(finite)
    summary["median_first_output_observation_seconds"]=float(np.median(finite))if finite else None
    a.output.mkdir(exist_ok=True)
    with (a.output/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
