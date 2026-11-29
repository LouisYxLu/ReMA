"""Frozen ReMA: sensors -> adaptive geometry -> memory/scoring -> identity revision."""
import copy,json,hashlib
from pathlib import Path
import numpy as np
import torch
import controller, runtime as rt, ledger
from startup import run
from network import GraphMemoryNetwork,attach
from bank import reconcile
from policies import prior_selection,events_stream
from fresh_commit import fresh_commit_ops
from features_cached import SceneFeatures as CachedFeatures

def sensor_hash(inp):
    h=hashlib.sha256()
    for key in sorted(inp):
        value=np.ascontiguousarray(inp[key]);h.update(key.encode());h.update(str(value.dtype).encode());h.update(str(value.shape).encode());h.update(value.tobytes())
    return h.hexdigest()

def prepare(inp,cfg,progress=print,geometry=None):
    if geometry is None:
        teachers,report=run(inp,progress)
    else:
        geometry=Path(geometry);info=json.loads(geometry.with_suffix(".json").read_text())
        if sensor_hash(inp)!=info["sensor_sha256"]:raise ValueError("Cached geometry does not match current sensor CSVs")
        with np.load(geometry,allow_pickle=False) as z:
            teachers=[{key:z[f"{i}_{key}"] for key in ["predictions","locations","H_trace"]}for i in range(3)]
        report=info["report"];progress("using verified sensor-only geometry trace; startup computation skipped")
    if teachers is None:return None,report
    selected=prior_selection(inp,teachers,report["first_output_step"],report.get("epochs",[])) if cfg["selector_physical_prior"] else None
    old=controller.selection
    if selected is not None:controller.selection=lambda *a,**k:selected
    try:p,_=rt.make_prepared(inp,teachers,report)
    finally:controller.selection=old
    p["report"]=report;p=reconcile(p)
    # Match the validated simplification exactly; audit/current-window geometry stays unchanged.
    d=copy.copy(p["data"]);p=dict(p,data=d);d.captured=list(d.captured);d._stored_visual_geo={}
    for t in range(d.start,d.T):d.captured[t]=CachedFeatures.frame(d,t)
    return p,report

def predict(inp,cfg,model_folder,progress=print,geometry=None):
    p,report=prepare(inp,cfg,progress,geometry)
    if p is None:
        return np.full(inp["video_mask"].shape,-1,np.int32),report
    return score_prepared(p,cfg,model_folder),report

def score_prepared(p,cfg,model_folder):
    model=GraphMemoryNetwork().eval()
    model.load_state_dict(torch.load(Path(model_folder)/"weights.pt",map_location="cpu",weights_only=True))
    if cfg["neural"]!="legacy":attach(model)
    model.use_memory=cfg["neural"]!="off";model.requires_grad_(False)
    cal=np.asarray(json.loads((Path(model_folder)/"calibration.json").read_text())["calibration"])
    frames=rt.calibrated(rt.raw_scores(model,p),cal)
    physical=rt.sweep(rt.m,p,None)
    stream,kind=events_stream(frames,p,cfg,physical,cfg["hold_unresolved"])
    stream=fresh_commit_ops(stream,kind,physical,p["data"])
    support,_=ledger.ledger(rt.m,p,stream,kind)
    return rt.predict(frames,p,cfg["setting"],identity=support)
