import numpy as np
import torch
from geometry import assignment_with_rejection
from evidence import window_evidence,witnesses
def assign(frame, scores, visual_count):
    cost = -scores.copy()
    cost[~frame["candidate"]] = np.inf
    rows, columns = assignment_with_rejection(cost, 0.0)
    out = np.full(visual_count, -1, np.int32)
    out[frame["vi"][rows]] = frame["ai"][columns]
    return out

def score_frames(model, data, calibration):
    frames = [None] * data.T
    bank = {}
    last_seen = np.full(data.V, -999)
    last_track=last_seen.copy(); position=np.zeros((data.V,2)); reset=np.zeros(data.V,int); metadata={}
    data.bank_reconciled=True
    for t in range(data.start, data.T):
        visible=np.flatnonzero(data.inputs['video_mask'][t])
        changed=[int(i) for i in visible if last_track[i]>=0 and (t-last_track[i]>6 or np.linalg.norm((data.center[t,i]-position[i])/data.scale)>.25)]
        for i in changed:reset[i]=t;bank.pop(i,None)
        last_track[visible]=t;position[visible]=data.center[t,visible]
        last_seen[data.inputs["video_mask"][t]] = t
        bank = {i: r for i, r in bank.items() if t - last_seen[i] <= 24}
        data.memory[t] = sorted(bank.values(), key=lambda r: r[3], reverse=True)[:32]
        f = data.frame(t)
        ev = window_evidence(data, t, vi=f["vi"], ai=f["ai"])
        with torch.no_grad():
            logits = model(f["tensors"]).numpy()
        margin = logits[:, :-1] - logits[:, -1, None]
        pair = f["tensors"]["pair"].numpy()
        row_best = np.max(margin, axis=1, initial=-12)
        column_best = np.max(margin, axis=0, initial=-12)
        phi = np.concatenate(
            [
                np.ones((*margin.shape, 1)),
                margin[..., None] / 4,
                pair,
                ev["features"],
                np.broadcast_to(row_best[:, None, None] / 4, (*margin.shape, 1)),
                np.broadcast_to(column_best[None, :, None] / 4, (*margin.shape, 1)),
            ],
            -1,
        ).astype(np.float32)
        phi = np.clip(np.nan_to_num(phi), -6, 6)
        frames[t] = dict(
            vi=f["vi"],
            ai=f["ai"],
            candidate=f["tensors"]["candidate"].numpy(),
            base=margin + np.clip(phi @ calibration, -4, 4),
        )
        if t >= data.start + 6 and (t - data.start) % 6 == 0:
            obs = t - 6
            old = frames[obs]
            for row,i in enumerate(old['vi']):metadata[obs,int(i)]=row
            for at in sorted({k[0] for k in metadata}):
                if t-at>24:continue
                older=frames[at]
                audit=witnesses(window_evidence(data,t,start=at-17,end=min(t+1,at+25),vi=older['vi'],ai=older['ai']))
                for (root,i),row in metadata.items():
                    if root!=at or at<reset[i]:continue
                    local=int(audit['label'][row]);j=int(older['ai'][local]) if local>=0 else local;q=float(audit['quality'][row]);current=bank.get(i)
                    if at==obs:
                        if j>=0 and data.inputs['video_mask'][at,i] and data.inputs['ais_mask'][at,j]:bank[i]=(at,i,j,t,q)
                        elif j==-1:bank.pop(i,None)
                    elif current is not None and current[0]==at:
                        if j>=0:bank[i]=(at,i,j,current[3],q)
                        elif j==-1:bank.pop(i,None)
            metadata={k:v for k,v in metadata.items() if t-k[0]<=24}

    return frames

def audit_events(frames, data, offset, weak_weight):
    events, metadata = ([], {})
    for t in range(data.start + 6, data.T, 6):
        obs = t - 6
        for row, i in enumerate(frames[obs]["vi"]):
            metadata[obs, int(i)] = dict(row=row, label=-2)
        for obs in sorted({k[0] for k in metadata}):
            if t - obs > 24:
                continue
            old = frames[obs]
            audit = witnesses(
                window_evidence(
                    data, t, start=obs - 17, end=min(t + 1, obs + 25), vi=old["vi"], ai=old["ai"]
                ),
                offset=offset,
            )
            for key, m in metadata.items():
                if key[0] != obs:
                    continue
                row = m["row"]
                local = int(audit["label"][row])
                label = int(old["ai"][local]) if local >= 0 else local
                if label == -1 and audit["reason"][row] != 3:
                    label = -2
                previous = m["label"]
                if previous == label:
                    continue
                if previous != -2:
                    events.append(
                        dict(
                            step=t,
                            event="retract",
                            observation=obs,
                            visual=key[1],
                            previous=previous,
                            next=label,
                        )
                    )
                m["label"] = label
                if label != -2:
                    events.append(
                        dict(
                            step=t,
                            event="positive" if label >= 0 else "null",
                            observation=obs,
                            visual=key[1],
                            label=label,
                            weight=1.0,
                        )
                    )
        metadata = {k: v for k, v in metadata.items() if t - k[0] <= 24}
    if weak_weight <= 0:
        return events
    basepred = np.full((data.T, data.V), -1, np.int32)
    by_time = {}
    extra = []
    for e in events:
        by_time.setdefault(e["step"], []).append(e)
    for t in range(data.start, data.T):
        f = frames[t]
        basepred[t] = assign(f, f["base"], data.V)
        if t < data.start + 6 or (t - data.start) % 6:
            continue
        obs = t - 6
        old = frames[obs]
        notified = {
            e["visual"]
            for e in by_time.get(t, [])
            if e["observation"] == obs and e["event"] in ["positive", "null"]
        }
        for row, i in enumerate(old["vi"]):
            if int(i) in notified:
                continue
            j = int(basepred[obs, i])
            if (
                j < 0
                or np.sum(basepred[obs : t + 1, i] == j) < 6
                or np.sum(data.consensus[obs : t + 1, i] == j) < 4
            ):
                continue
            columns = np.flatnonzero(old["ai"] == j)
            if not len(columns):
                continue
            c = int(columns[0])
            rivals = old["base"][row].copy()
            chosen = float(rivals[c])
            rivals[c] = -np.inf
            if chosen - max(0.0, float(np.max(rivals, initial=-np.inf))) < 0.5:
                continue
            extra.append(
                dict(
                    step=t,
                    event="positive",
                    observation=obs,
                    visual=int(i),
                    label=j,
                    weight=weak_weight,
                )
            )
    return sorted(events + extra, key=lambda e: (e["step"], e["event"] == "positive"))
