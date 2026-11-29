"""Original initializer plus distinct competing correspondence hypotheses.

Only initialization is extended; the post-initialization geometry.py is unchanged.
"""
import numpy as np
from geometry import (_span, _progress, _greedy, warmup_count, fit_homography,
    assignment_with_rejection, apply_homography, ransac_homography)

def centres_with_competitors(inputs, cfg):
    """Multiple two-trajectory geometric hypotheses, using warmup only.

    Temporal progress ranks hypotheses; trajectory birth/death equality and ID
    strings are not features. All candidates are scored jointly across ships.
    A returned model is a provisional hypothesis, not a certified calibration.
    """
    rng = np.random.default_rng(cfg.seed)
    n = warmup_count(inputs, cfg)
    v, a = (inputs["video_xy"][:n], inputs["ais_xy"][:n])
    vm, am = (inputs["video_mask"][:n], inputs["ais_mask"][:n])
    moving_v = np.array(
        [i for i in range(v.shape[1]) if vm[:, i].sum() >= cfg.bootstrap_min_samples and _span(v[:, i]) > 25], int
    )
    moving_a = np.array(
        [i for i in range(a.shape[1]) if am[:, i].sum() >= cfg.bootstrap_min_samples and _span(a[:, i]) > 50], int
    )
    info = dict(
        status="insufficient_evidence",
        warmup_steps=n,
        moving_video_tracks=len(moving_v),
        moving_ais_tracks=len(moving_a),
        hypotheses_attempted=0,
        hypotheses_valid=0,
    )
    if len(moving_v) < 3 or len(moving_a) < 3:
        return (None, info, [])
    pair_options = []
    for i in moving_v:
        options = []
        for j in moving_a:
            ts = np.flatnonzero(vm[:, i] & am[:, j])
            if len(ts) < cfg.bootstrap_min_samples or _span(v[ts, i]) < 25 or _span(a[ts, j]) < 50:
                continue
            samples = ts[np.linspace(0, len(ts) - 1, min(14, len(ts)), dtype=int)]
            error = float(np.mean(np.abs(_progress(v[samples, i]) - _progress(a[samples, j]))))
            options.append((error, int(i), int(j), samples))
        pair_options.extend(sorted(options, key=lambda x: x[0]))
    if len(pair_options) < 3:
        return (None, info, [])
    snapshots = np.linspace(0, n - 1, min(12, n), dtype=int)
    vv, aa = (v[snapshots][:, moving_v], a[snapshots][:, moving_a])
    common = vm[snapshots][:, moving_v, None] & am[snapshots][:, None, moving_a]
    count = common.sum(axis=0)

    def score(H, exact=False):
        projected = apply_homography(vv, H)
        residual = np.linalg.norm(projected[:, :, None] - aa[:, None], axis=-1)
        valid = common & np.isfinite(residual)
        mean = np.sum(np.where(valid, np.minimum(residual, 4 * cfg.bootstrap_gate_m), 0), axis=0)
        mean /= np.maximum(valid.sum(axis=0), 1)
        mean[(count < 3) | (valid.sum(axis=0) != count)] = np.inf
        if exact:
            rr, cc = assignment_with_rejection(mean, cfg.bootstrap_gate_m)
            pairs = list(zip(rr, cc))
        else:
            pairs = _greedy(mean, cfg.bootstrap_gate_m)
        benefit = sum((1 - mean[i, j] / cfg.bootstrap_gate_m for i, j in pairs))
        return (
            float(benefit),
            [(int(moving_v[i]), int(moving_a[j]), float(mean[i, j])) for i, j in pairs],
        )

    candidates = []
    for trial in range(cfg.bootstrap_hypotheses):
        info["hypotheses_attempted"] += 1
        x, y = rng.choice(len(pair_options), 2, replace=False)
        _, i1, j1, ts1 = pair_options[x]
        _, i2, j2, ts2 = pair_options[y]
        if i1 == i2 or j1 == j2:
            continue
        source = np.concatenate([v[ts1, i1], v[ts2, i2]])
        dest = np.concatenate([a[ts1, j1], a[ts2, j2]])
        H = fit_homography(source, dest)
        if H is None:
            continue
        info["hypotheses_valid"] += 1
        benefit, pairs = score(H)
        if len(pairs) >= 3:
            candidates.append((benefit, H))
    if not candidates:
        return (None, info, [])
    best = None
    profiles = []; signatures = set()
    ordered = sorted(candidates, key=lambda x: x[0], reverse=True)
    for index, (_, H) in enumerate(ordered[:512]):
        benefit, pairs = score(H, exact=True)
        if index < 12 and (best is None or benefit > best[0]):
            best = (benefit, H, pairs)
        signature = tuple(sorted((i, j) for i, j, _ in pairs))
        if signature not in signatures and len(pairs) >= 3:
            profiles.append((benefit, H.copy(), pairs)); signatures.add(signature)
        if index >= 11 and len(profiles) >= 6: break
    benefit, H, pairs = best
    for _ in range(2):
        src, dst, groups = ([], [], [])
        for i, j, error in pairs:
            if error > cfg.bootstrap_gate_m * 0.65:
                continue
            ts = np.flatnonzero(vm[:, i] & am[:, j])
            ts = ts[np.linspace(0, len(ts) - 1, min(10, len(ts)), dtype=int)]
            src.extend(v[ts, i])
            dst.extend(a[ts, j])
            groups.extend([i] * len(ts))
        if len(set(groups)) < 3:
            break
        candidate, mask, diag = ransac_homography(
            np.asarray(src),
            np.asarray(dst),
            threshold=25.0,
            rng=rng,
            iterations=250,
            groups=np.asarray(groups),
        )
        if candidate is None:
            break
        new_benefit, new_pairs = score(candidate, exact=True)
        if new_benefit < benefit:
            break
        benefit, H, pairs = (new_benefit, candidate, new_pairs)
    info["profiles"] = [(benefit, H.copy(), pairs)] + profiles
    errors = [p[2] for p in pairs]
    info.update(
        status="provisional" if len(pairs) >= 3 else "insufficient_evidence",
        supported_tracks=len(pairs),
        unsupervised_benefit=benefit,
        median_association_residual_m=float(np.median(errors)),
        note="Confidence is internal consistency, not measured ground-truth accuracy.",
    )
    if len(pairs) < 3:
        return (None, info, [])
    memory = []
    for i, j, error in pairs:
        if error > cfg.pseudo_max_distance_m:
            continue
        ts = np.flatnonzero(vm[:, i] & am[:, j])
        for t in ts[np.linspace(0, len(ts) - 1, min(8, len(ts)), dtype=int)]:
            memory.append((int(t), int(i), int(j), v[t, i].copy(), a[t, j].copy()))
    return (H, info, memory)
