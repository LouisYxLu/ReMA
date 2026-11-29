"""Run python main.py; results contain visual-ID -> synthetic MMSI assignments."""
import argparse,csv,json,os,sys,time
from pathlib import Path
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ.setdefault(key,"1")
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequence",nargs="+",help="Sequence name(s); default: all 16")
    ap.add_argument("--split",choices=["Primary","R01","R02","R03","R04","R05"],default="Primary")
    ap.add_argument("--data-root",type=Path,default=ROOT/"data",help="Directory containing the separately supplied sequence folders")
    ap.add_argument("--output",type=Path,default=ROOT/"results")
    args=ap.parse_args()
    import numpy as np
    import torch
    from io_data import sensors
    from inference import predict
    from solver import install
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    records=json.loads((ROOT/"configs/sequences.json").read_text())
    repeated=args.split!="Primary"
    split_cfg=json.loads((ROOT/"reproduction"/args.split/"config.json").read_text()) if repeated else None
    names=args.sequence or (split_cfg["targets"] if repeated else list(records))
    if repeated:args.output=args.output/args.split
    for name in names:
        if name not in records:ap.error("Unknown sequence: "+name)
        if repeated and name not in split_cfg["targets"]:ap.error("Sequence is not a target of "+args.split)
    for name in names:
        required=[args.data_root/name/"metadata.json", args.data_root/name/"csv/visual.csv", args.data_root/name/"csv/ais.csv"]
        missing=[str(p) for p in required if not p.is_file()]
        if missing:
            ap.error("Dataset files are not distributed in this repository. See data/README.md and set --data-root. Missing: " + missing[0])
    # Inference is forbidden from reading annotations or frozen result arrays.
    forbidden={"fusion.csv"}
    def guard(event,values):
        if event=="open" and isinstance(values[0],(str,bytes)):
            path=Path(os.fsdecode(values[0])).resolve()
            if path.name in forbidden or ROOT/"reference_results" in path.parents or (ROOT/"reproduction" in path.parents and "predictions" in path.parts):
                raise RuntimeError("Inference cannot access reference annotations/results")
    sys.addaudithook(guard)
    print("Assignment solver:",install(),flush=True)
    for name in names:
        begin=time.monotonic();print("RUN",name,flush=True)
        inp,vi,ai,_=sensors(args.data_root/name)
        fid=args.split if repeated else records[name]["fold"]
        cfg=split_cfg if repeated else json.loads((ROOT/"configs/folds"/(fid+".json")).read_text())
        model_folder=ROOT/"reproduction"/fid/"models" if repeated else ROOT/"models"/fid
        pred,report=predict(inp,cfg,model_folder,lambda m:print(name,m,flush=True))
        out=args.output/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"predictions.npz",ReMA=pred)
        first=report.get("first_output_step",len(inp["times"]))
        with (out/"matches.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["Time","VideoID","MMSI","Status"])
            for t in range(len(inp["times"])):
                for i in np.flatnonzero(inp["video_mask"][t]):
                    j=int(pred[t,i])
                    status="waiting" if t<first else ("matched" if j>=0 else "unmatched")
                    w.writerow([np.datetime_as_string(inp["times"][t],unit="s"),vi[i],ai[j] if j>=0 else "",status])
        report.update(sequence=name,fold=fid,elapsed_seconds=time.monotonic()-begin,reference_annotations_read=False,
                      geometry_source="recomputed-from-csv")
        (out/"startup.json").write_text(json.dumps(report,indent=2))
        print("SAVED",out/"matches.csv","seconds",round(report["elapsed_seconds"],1),flush=True)
if __name__=="__main__":main()
