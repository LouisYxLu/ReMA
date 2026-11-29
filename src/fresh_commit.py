import numpy as np

def fresh_commit_ops(stream, kind, physical, data, audit_steps=6):
    if kind != 'ops':
        return stream
    by = {}
    for e in stream:
        by.setdefault(int(e['step']), [[], []])[0].append(e)
    for e in physical['events']:
        if e.get('event') == 'positive':
            by.setdefault(int(e['step']), [[], []])[1].append(e)
    expected = {}
    out = []
    for t, (ops, confirmations) in sorted(by.items()):
        touched = set()
        for e in ops:
            k = int(e['observation']), int(e['visual'])
            expected[k] = (int(e['label']), float(e['weight'])) if e['action'] == 'put' else None
            touched.add(k)
            out.append(e)
        for e in confirmations:
            k = int(e['observation']), int(e['visual'])
            desired = expected.get(k)
            if k in touched or desired is None or desired[0] != int(e['label']):
                continue
            lo = max(0, t - audit_steps + 1)
            i, j = k[1], desired[0]
            fresh = data.inputs['video_mask'][lo:t+1, i] & data.inputs['ais_mask'][lo:t+1, j]
            if not np.any(fresh):
                continue
            out.append(dict(step=t, observation=k[0], visual=i, action='put',
                            label=j, weight=desired[1], fresh_commit=True))
            touched.add(k)
    return out
