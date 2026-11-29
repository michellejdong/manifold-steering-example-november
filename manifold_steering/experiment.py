"""Backend-agnostic experiment: fit manifolds, steer with every method, score, export."""
import pickle, time, os
import numpy as np
from scipy.sparse.csgraph import shortest_path
from .geometry import (make_manifold, SphereProductManifold, torus_reference, BehaviorManifold, hellinger_embed,
                       chart_geodesic_matrix, metric_agreement, relative_neighbourhood_graph)
from .steering import (METHODS, linear_path, PCAManifold, ambient_path, tangent_flow_path, GraphGeodesic,
                       DiscoveredGeometry)
from .backends import grid_adjacency, grid_routes


def _pca_basis(X, k=3):
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = S ** 2 / max((S ** 2).sum(), 1e-30)
    return mu, Vt[:k], var[:k]


def _lcs(a, b):
    L = np.zeros((len(a) + 1, len(b) + 1), int)
    for i in range(len(a)):
        for j in range(len(b)):
            L[i + 1, j + 1] = L[i, j] + 1 if a[i] == b[j] else max(L[i, j + 1], L[i + 1, j])
    return int(L[-1, -1])


def _dedupe(seq):
    out = []
    for a in seq:
        if not out or out[-1] != a:
            out.append(a)
    return out


def order_metrics(P, s, t, GD):
    """Does the most likely answer walk to the target one neighbour at a time?

    GD is the distance in the concept graph in which two answers are joined if they are
    neighbours or lie on a common face (so a geodesic crossing a face is not penalised).
    coverage: the answer's distance to the target should pass through every level
              L, L-1, ..., 0 in order (L = distance from start to target)
    skips   : number of jumps between answers that are not joined in that graph"""
    n = GD.shape[0]
    arg = P[:, :n].argmax(1)
    ok = P[:, :n].max(1) >= P[:, n]
    real = _dedupe([int(a) for a, o in zip(arg, ok) if o])
    levels = _dedupe([int(GD[a, t]) for a in real])
    expected = list(range(int(GD[s, t]), -1, -1))
    coverage = _lcs(expected, levels) / len(expected)
    skips = sum(int(GD[a, b] > 1) for a, b in zip(real[:-1], real[1:]))
    return coverage, skips


def _class_stats(task, H, P):
    n_cls = int(np.prod(task.shape))
    cls = task.cls
    correct = P[:, :n_cls].argmax(1) == cls
    fit = ~task.held_out
    use_correct = all((fit & correct & (cls == c)).sum() >= 3 for c in range(n_cls))
    fit_c = fit & correct if use_correct else fit
    if not all((fit_c & (cls == c)).any() for c in range(n_cls)):
        raise RuntimeError(f"{task.name}: some class has no fitting prompts")
    C = np.stack([H[fit_c & (cls == c)].mean(0) for c in range(n_cls)])
    Pc = np.stack([P[fit_c & (cls == c)].mean(0) for c in range(n_cls)])
    return n_cls, cls, correct, fit, use_correct, fit_c, C, Pc


def scan_layers(backend, task, layers, n_probe=3, seed=0, log=print):
    """Where is the concept causally 'answer-organised'?  For each layer, overwrite the
    residual with every class centroid and count how often the output becomes that class
    (centroid-patching efficacy); also report the between-class share of variance."""
    rng = np.random.default_rng(seed)
    n_cls = int(np.prod(task.shape))
    fit = ~task.held_out
    probe = rng.choice(np.where(task.held_out)[0], size=min(n_probe, int(task.held_out.sum())), replace=False)
    out = []
    for L in layers:
        H, _ = backend.collect(task, L)
        H = H.astype(np.float64)
        C = np.stack([H[fit & (task.cls == c)].mean(0) for c in range(n_cls)])
        eff = np.mean([(backend.steer(task, int(i), L, C.astype(np.float32))[:, :n_cls + 1].argmax(1)
                        == np.arange(n_cls)).mean() for i in probe])
        tot = ((H[fit] - H[fit].mean(0)) ** 2).sum()
        wit = ((H[fit] - C[task.cls[fit]]) ** 2).sum()
        out.append({"layer": int(L), "patch": float(eff), "between": float(1 - wit / tot)})
        log(f"  scan {task.name} L{L}: centroid patching {eff:.2f}, between-class variance {1 - wit / tot:.2f}")
    return out


def pick_layer(scan):
    best = max(r["patch"] for r in scan)
    for r in scan:
        if r["patch"] >= 0.9 * best:
            return r["layer"]


def concept_layout(task, adj):
    """2-D coordinates for drawing the concept graph: ring, line, grid, or a Schlegel-style
    projection of the sphere (stereographic from the centre of a pentagon, radii compressed)."""
    n = int(np.prod(task.shape))
    if task.geometry == "circle":
        a = 2 * np.pi * np.arange(n) / n
        return np.stack([np.sin(a), -np.cos(a)], 1)
    if task.geometry == "line":
        return np.stack([np.linspace(0, 1, n), np.zeros(n)], 1)
    if task.geometry == "torus":
        idx = np.stack(np.unravel_index(np.arange(n), task.shape), 1)
        return np.stack([idx[:, 1], idx[:, 0]], 1).astype(float)
    X = np.asarray(task.coords, float)
    nb = [np.where(adj[v])[0].tolist() for v in range(n)]
    cyc = None

    def walk(path):
        nonlocal cyc
        if cyc is not None:
            return
        if len(path) == 5:
            if path[0] in nb[path[-1]]:
                cyc = path
            return
        for w in nb[path[-1]]:
            if w not in path:
                walk(path + [w])

    walk([0])
    pole = X[cyc].mean(0); pole /= np.linalg.norm(pole)
    e1 = X[0] - (X[0] @ pole) * pole; e1 /= np.linalg.norm(e1); e2 = np.cross(pole, e1)
    x, y, z = X @ e1, X @ e2, X @ pole
    r = np.sqrt(x ** 2 + y ** 2) / (1 - z)
    rr = r ** 0.5 / (r ** 0.5).max()
    ang = np.arctan2(y, x)
    return np.stack([rr * np.cos(ang), rr * np.sin(ang)], 1)


def _edge_scores(A_found, A_true):
    iu = np.triu_indices(len(A_true), 1)
    f, t = A_found[iu], A_true[iu]
    return {"precision": float((f & t).sum() / max(1, f.sum())), "recall": float((f & t).sum() / max(1, t.sum())),
            "edges_found": int(f.sum()), "edges_true": int(t.sum())}


def run_task(backend, task, layer, T=21, max_eval_per_class=4, pca_k=64, knn=8, seed=0, ckpt=None,
             deadline=None, log=print, viz_sources=8, manifold="auto", routes=None, light=False):
    """Returns a result dict, or None if the deadline hit (state saved to `ckpt`).
    `routes` overrides the task's routes; `light=True` returns per-route scores only."""
    rng = np.random.default_rng(seed)
    state = None
    if ckpt and os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            state = pickle.load(f)
    if state is None:
        H, P = backend.collect(task, layer)                       # (N, d), (N, n+1)
        state = {"H": H.astype(np.float32), "P": P.astype(np.float32), "traj": {}}
        if ckpt:
            with open(ckpt, "wb") as f:
                pickle.dump(state, f)
    H, P = state["H"].astype(np.float64), state["P"].astype(np.float64)
    n_cls, cls, correct, fit, use_correct, fit_c, C, Pc = _class_stats(task, H, P)
    Sc = hellinger_embed(Pc)

    if manifold == "kernel" and task.geometry in ("circle", "torus"):   # cross-check of the chart-free fit
        ref = torus_reference(task.shape)
        factory = lambda Cx: SphereProductManifold(Cx, ref, factors=(2,) * len(task.shape))
    else:
        factory = lambda Cx: make_manifold(task.geometry, task.shape, task.periodic, Cx, task.coords)
    man = factory(C)
    beh = BehaviorManifold(factory(Sc))
    pca = PCAManifold(H[fit], C, factory, k=pca_k)
    sub = np.concatenate([rng.permutation(np.where(fit & (cls == c))[0])[:25] for c in range(n_cls)])
    graph = GraphGeodesic(H[sub], C, k=knn)
    disc = DiscoveredGeometry(C)
    knots = man.knot_coords()
    adj = task.adjacency if task.adjacency is not None else grid_adjacency(task.shape, task.periodic)
    GD = shortest_path(adj.astype(float), unweighted=True, directed=False).astype(int)
    fadj = task.face_adjacency if task.face_adjacency is not None else adj
    FD = shortest_path(fadj.astype(float), unweighted=True, directed=False).astype(int)
    if routes is None:
        routes = task.routes if task.routes is not None else grid_routes(task.geometry, task.shape, task.periodic)
    iu = np.triu_indices(n_cls, 1)
    chord = np.linalg.norm(C[:, None] - C[None], axis=-1)
    spacing = float(chord[adj].mean())                            # mean distance between neighbouring centroids

    mu_a, B_a, var_a = _pca_basis(C)
    mu_b, B_b, var_b = _pca_basis(Sc)
    pa = lambda X: (np.atleast_2d(X) - mu_a) @ B_a.T
    pb = lambda Pm: (hellinger_embed(np.atleast_2d(Pm)) - mu_b) @ B_b.T

    # evaluation prompts: held-out, stratified by class
    eval_idx = []
    for c in range(n_cls):
        pool = np.where(task.held_out & (cls == c) & (correct | ~use_correct))[0]
        if len(pool) == 0:                               # model never right on held-out prompts of this class
            pool = np.where(task.held_out & (cls == c))[0]
        eval_idx += list(rng.permutation(pool)[:max_eval_per_class])
    jobs = [(int(i), ri) for i in eval_idx for ri, r in enumerate(routes) if r["tgt"][cls[i]] >= 0]
    for ji, (i, ri) in enumerate(jobs):
        if (i, ri) in state["traj"]:
            continue
        if deadline and time.time() > deadline:
            with open(ckpt, "wb") as f:
                pickle.dump(state, f)
            log(f"[{task.name}] paused at {ji}/{len(jobs)} trajectories")
            return None
        s = int(cls[i]); tc = int(routes[ri]["tgt"][s]); h = H[i]
        paths = {
            "linear": linear_path(h, C[s], C[tc], T),
            "pca_spline": pca.path(h, knots[s], knots[tc], T),
            "ambient_replace": ambient_path(man, h, knots[tc], T, keep_offset=False)[0],
            "ambient_tangent": ambient_path(man, h, knots[tc], T)[0],
            "tangent_flow": tangent_flow_path(man, h, C[tc] - C[s], T)[0],
            "graph_geodesic": graph.path(h, tc, T),
            "discovered": disc.path(h, tc, T)[0],
        }
        stack = np.concatenate([paths[m] for m in METHODS]).astype(np.float32)
        Pp = backend.steer(task, i, layer, stack).reshape(len(METHODS), T, n_cls + 1).astype(np.float64)
        recs = {}
        for mi, m in enumerate(METHODS):
            Pm, path = Pp[mi], paths[m]
            dev = beh.deviation(Pm)
            Sm = hellinger_embed(Pm)
            steps = np.sqrt(((Sm[1:] - Sm[:-1]) ** 2).sum(1) / 2)
            act = np.linalg.norm(path - man.point(man.project(path)), axis=1) / spacing
            cov, skips = order_metrics(Pm, s, tc, FD)
            recs[m] = {
                "end_correct": float(Pm[-1].argmax() == tc), "end_p_target": Pm[-1, tc],
                "coverage": cov, "skips": skips, "max_step": steps.max(),
                "other_max": Pm[:, n_cls].max(), "other_mean": Pm[:, n_cls].mean(),
                "behavior_dev": dev.mean(), "behavior_dev_max": dev.max(),
                "start_shift": np.sqrt(((Sm[0] - hellinger_embed(P[i])) ** 2).sum() / 2),
                "act_dist": act.mean(),
                "norm_min_ratio": (np.linalg.norm(path, axis=1) / np.linalg.norm(h)).min(),
            }
        state["traj"][(i, ri)] = {
            "rec": recs, "tgt": tc, "probs": Pp.astype(np.float32),
            "dev": np.stack([beh.deviation(Pp[mi]) for mi in range(len(METHODS))]).astype(np.float32),
            "act3": np.stack([pa(paths[m]) for m in METHODS]).astype(np.float32),
            "beh3": np.stack([pb(Pp[mi]) for mi in range(len(METHODS))]).astype(np.float32)}
    if ckpt:
        with open(ckpt, "wb") as f:
            pickle.dump(state, f)
    if not state["traj"]:
        raise RuntimeError(f"{task.name}: no held-out prompts to steer")

    # ------------------------------ scoring --------------------------------
    keys = list(next(iter(state["traj"].values()))["rec"][METHODS[0]])

    def agg(items):
        mean = {m: {k: float(np.mean([tr["rec"][m][k] for tr in items])) for k in keys} for m in METHODS}
        se = {m: {k: float(np.std([tr["rec"][m][k] for tr in items]) / np.sqrt(len(items))) for k in keys}
              for m in METHODS}
        return mean, se

    metrics, metrics_se = agg(list(state["traj"].values()))
    by_route, route_info = {}, []
    for ri, r in enumerate(routes):
        items = [tr for (i, rj), tr in state["traj"].items() if rj == ri]
        if not items:
            continue
        by_route[r["label"]] = dict(zip(("mean", "se"), agg(items)))
        steps = [int(GD[int(cls[i]), tr["tgt"]]) for (i, rj), tr in state["traj"].items() if rj == ri]
        route_info.append({"label": r["label"], "hard": bool(r["hard"]), "n": len(items),
                           "graph_steps": float(np.mean(steps)), "x": r.get("x"), "angle": r.get("angle")})
    if light:
        return {"task": task.name, "label": task.label, "geometry": task.geometry, "layer": layer,
                "n_eval_traj": len(state["traj"]), "methods": list(METHODS),
                "routes": route_info, "metrics_by_route": by_route}

    # profiles along the path, averaged over all runs of a route, per method:
    # [P(target answer), P(outside the concept), distance from the behaviour manifold]
    dirty = False
    for tr in state["traj"].values():
        if "dev" not in tr:                                        # caches written before this field existed
            tr["dev"] = np.stack([beh.deviation(tr["probs"][mi].astype(np.float64))
                                  for mi in range(len(METHODS))]).astype(np.float32)
            dirty = True
    if dirty and ckpt:
        with open(ckpt, "wb") as f:
            pickle.dump(state, f)
    curves = {}
    for ri, r in enumerate(routes):
        acc = []
        for (i, rj), tr in state["traj"].items():
            if rj != ri:
                continue
            Pm = tr["probs"].astype(np.float64)
            acc.append(np.stack([Pm[:, :, tr["tgt"]], Pm[:, :, n_cls], tr["dev"].astype(np.float64)], axis=-1))
        if acc:
            mean = np.mean(acc, axis=0)                            # (M, T, 3)
            curves[r["label"]] = {m: np.round(mean[mi], 4).tolist() for mi, m in enumerate(METHODS)}

    Dh = chart_geodesic_matrix(man)
    Dy = chart_geodesic_matrix(beh.man, normalise=True)
    geo = {"manifold_r": float(np.corrcoef(Dh[iu], Dy[iu])[0, 1]),
           "linear_r": float(np.corrcoef(chord[iu], Dy[iu])[0, 1])}
    isometry = metric_agreement(man, beh)
    pair_dist = [[int(i), int(j), round(float(Dh[i, j] / spacing), 3), round(float(chord[i, j] / spacing), 3),
                  round(float(Dy[i, j]), 3)] for i, j in zip(*iu)]
    graph = {"layout": np.round(concept_layout(task, adj), 4).tolist(),
             "true": [[int(i), int(j)] for i, j in zip(*np.where(np.triu(adj, 1)))],
             "raw": [[int(i), int(j), round(float(disc.ratio[i, j]), 2)] for i, j in zip(*np.where(np.triu(disc.A_raw, 1)))],
             "used": [[int(i), int(j)] for i, j in zip(*np.where(np.triu(disc.A, 1)))]}
    discovery = {"activation": _edge_scores(disc.A, adj), "activation_raw": _edge_scores(disc.A_raw, adj),
                 "behavior": _edge_scores(relative_neighbourhood_graph(Sc)[0], adj)}
    floor = float(beh.deviation(P[eval_idx]).mean())              # how far natural outputs sit from the manifold

    # ------------------------------ viz export -----------------------------
    r3 = lambda X: np.round(np.asarray(X, float), 3).tolist()
    bpt = lambda U: (beh.point(U) - mu_b) @ B_b.T
    if man.k == 1:
        if hasattr(man, "axes"):
            ax = man.axes[0]
            u = np.linspace(ax.lo, ax.hi, 20 * task.shape[0] + 1)[:, None]
        else:                                                      # kernel circle: closed loop
            u = man.dense_chart(20 * task.shape[0]); u = np.vstack([u, u[:1]])
        curves_a, curves_b = [r3(pa(man.point(u)))], [r3(bpt(u))]
    else:                                                          # one curve per edge of the concept graph
        curves_a, curves_b = [], []
        for i, j in zip(*np.where(np.triu(adj, 1))):
            U = man.chart_path(knots[i], knots[j], 7)
            curves_a.append(r3(pa(man.point(U)))); curves_b.append(r3(bpt(U)))
    samp = rng.permutation(len(H))[:350]
    groups = {}
    for (i, ri), tr in state["traj"].items():
        groups.setdefault((int(cls[i]), ri), []).append(tr)
    src_classes = sorted({k[0] for k in groups})
    if len(src_classes) > viz_sources:
        keep = set(np.array(src_classes)[np.linspace(0, len(src_classes) - 1, viz_sources).round().astype(int)].tolist())
    else:
        keep = set(src_classes)
    pairs = []
    for (s_c, ri), trs in sorted(groups.items()):
        if s_c not in keep:
            continue
        tc = trs[0]["tgt"]
        # one representative held-out prompt per route: averaging paths over prompts would
        # blur routes that legitimately differ (e.g. different great circles to an antipode)
        rep = trs[0]
        Pm = rep["probs"].astype(np.float64)                                       # (M, T, n+1)
        if n_cls <= 13:
            rows = list(range(n_cls))
        else:
            big = np.where(Pm[:, :, :n_cls].max(axis=(0, 1)) >= 0.06)[0].tolist()
            rows = sorted(set(big) | {s_c, tc},
                          key=(lambda j: j) if man.k == 1 else (lambda j: (GD[s_c, j], j)))
        entry = {"src": s_c, "tgt": tc, "route": routes[ri]["label"], "hard": bool(routes[ri]["hard"]),
                 "n": len(trs), "rows": [int(j) for j in rows], "methods": {}}
        for mi, m in enumerate(METHODS):
            entry["methods"][m] = {
                "act": r3(rep["act3"][mi]), "beh": r3(rep["beh3"][mi]),
                "probs": np.round(1000 * Pm[mi][:, rows + [n_cls]]).astype(int).tolist()}   # per mille
        pairs.append(entry)
    offs = np.linalg.norm(H[fit] - man.point(man.project(H[fit])), axis=1)
    return {
        "task": task.name, "label": task.label, "geometry": task.geometry, "shape": list(task.shape),
        "periodic": list(task.periodic), "class_names": task.class_names, "layer": layer,
        "n_prompts": int(len(H)), "n_fit": int(fit_c.sum()), "n_eval_traj": len(state["traj"]),
        "accuracy": float(correct.mean()), "fit_on_correct_only": bool(use_correct),
        "d_model": int(H.shape[1]), "pca_k": pca.k, "T": T, "methods": list(METHODS),
        "manifold_kind": type(man).__name__,
        "kernel_length_scale": ({"activation": man.length_scale, "behavior": beh.man.length_scale}
                                if hasattr(man, "length_scale") else None),
        "offset_norm_over_spacing": float(offs.mean() / spacing), "behavior_dev_natural": floor,
        "metrics": metrics, "metrics_se": metrics_se, "metrics_by_route": by_route, "routes": route_info,
        "geodesic_corr": geo, "isometry": isometry, "discovery": discovery,
        "curves": curves, "pair_dist": pair_dist, "graph": graph,
        "viz": {
            "var_act": r3(var_a), "var_beh": r3(var_b),
            "centroids_act": r3(pa(C)), "centroids_beh": r3((Sc - mu_b) @ B_b.T),
            "curves_act": curves_a, "curves_beh": curves_b,
            "found_edges": [[int(i), int(j)] for i, j in zip(*np.where(np.triu(disc.A, 1)))],
            "points_act": r3(pa(H[samp])), "points_beh": r3(pb(P[samp])), "points_cls": cls[samp].tolist(),
            "pairs": pairs,
        },
    }
