"""CLI.  Examples
  python -m manifold_steering.run --backend toy --ckpt results/toy.pt --out results/toy.json
  python -m manifold_steering.run --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
         --tasks weekdays,months,hours --layer-frac 0.7 --out results/qwen15.json --time-budget 150
Exit code 0 = finished, 3 = paused on the time budget (run the same command again to resume).
"""
import argparse, json, os, sys, time
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["toy", "hf"], required=True)
    ap.add_argument("--ckpt"); ap.add_argument("--model")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--layer", help="block index, or 'auto' to scan"); ap.add_argument("--layer-frac", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=21)
    ap.add_argument("--eval-per-class", type=int, default=4)
    ap.add_argument("--pca-k", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device"); ap.add_argument("--threads", type=int)
    ap.add_argument("--time-budget", type=float, help="seconds; pause and checkpoint when exceeded")
    ap.add_argument("--scan", action="store_true", help="record the layer scan even when --layer is fixed")
    ap.add_argument("--sweep", action="store_true",
                    help="steer to targets at every distance and record scores only (needs a fixed --layer)")
    ap.add_argument("--manifold", default="auto", choices=["auto", "kernel"],
                    help="'kernel' fits circles and tori with the chart-free kernel manifold (cross-check)")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + a.time_budget if a.time_budget else None
    if a.threads:
        torch.set_num_threads(a.threads)
    from .experiment import run_task
    log = lambda *s: print(*s, flush=True)
    if a.backend == "toy":
        from .backends import ToyBackend
        be = ToyBackend(a.ckpt); tasks = be.tasks()
    else:
        from .hf_backend import HFBackend
        from .concepts import CONCEPTS
        be = HFBackend(a.model, device=a.device, batch_size=a.batch_size, log=log)
        names = list(CONCEPTS) if a.tasks == "all" else a.tasks.split(",")
        tasks = [t for t in (be.make_task(n) for n in names) if t is not None]
    if a.tasks != "all":
        tasks = [t for t in tasks if t.name in a.tasks.split(",")]
    from .experiment import scan_layers, pick_layer
    lo = 0 if a.backend == "toy" else int(0.3 * be.n_layers)
    cand = list(range(lo, be.n_layers, max(1, (be.n_layers - lo) // 12)))
    if a.layer != "auto":
        fixed = int(a.layer) if a.layer is not None else int(round(a.layer_frac * be.n_layers)) - 1
    log(f"model={be.name} blocks={be.n_layers}; load {time.time() - t0:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stem = os.path.splitext(a.out)[0]
    results, paused = [], False
    if a.sweep:
        from .backends import grid_sweep_routes
        for task in tasks:
            part = f"{stem}.{task.name}.sweep.json"
            if os.path.exists(part):
                results.append(json.load(open(part))); continue
            routes = be.sweep_routes(task) if hasattr(be, "sweep_routes") else \
                grid_sweep_routes(task.geometry, task.shape, task.periodic)
            per = max(1, min(a.eval_per_class, 120 // int(np.prod(task.shape))))
            res = run_task(be, task, fixed, T=a.T, max_eval_per_class=per, pca_k=a.pca_k,
                           ckpt=f"{stem}.{task.name}.L{fixed}.sweep.ckpt", deadline=deadline, log=log,
                           manifold=a.manifold, routes=routes, light=True)
            if res is None:
                log("PAUSED: run the same command again to continue"); sys.exit(3)
            json.dump(res, open(part, "w")); results.append(res)
            log(f"[{task.name}] sweep: " + " ".join(
                f"{r['label']}:{res['metrics_by_route'][r['label']]['mean']['linear']['coverage']:.2f}/"
                f"{res['metrics_by_route'][r['label']]['mean']['ambient_tangent']['coverage']:.2f}" for r in res["routes"]))
        json.dump({"model": be.name, "seed": getattr(be, "seed", None), "n_layers": be.n_layers, "tasks": results},
                  open(a.out, "w"))
        log(f"done -> {a.out} ({time.time() - t0:.0f}s)")
        return
    for task in tasks:
        part = f"{stem}.{task.name}.json"
        if os.path.exists(part):
            results.append(json.load(open(part))); continue
        scan_file, scan = f"{stem}.{task.name}.scan.json", None
        if a.layer == "auto" or a.scan:
            if os.path.exists(scan_file):
                scan = json.load(open(scan_file))
            else:
                scan = scan_layers(be, task, cand, log=log); json.dump(scan, open(scan_file, "w"))
        layer = pick_layer(scan) if a.layer == "auto" else fixed
        log(f"[{task.name}] intervening after block {layer} of {be.n_layers}")
        try:
            res = run_task(be, task, layer, T=a.T, max_eval_per_class=a.eval_per_class, pca_k=a.pca_k,
                           ckpt=f"{stem}.{task.name}.L{layer}.ckpt", deadline=deadline, log=log,
                           manifold=a.manifold)
        except RuntimeError as e:
            log(f"[skip] {e}"); continue
        if res is None:
            paused = True; break
        res["layer_scan"] = scan; res["n_layers"] = be.n_layers
        json.dump(res, open(part, "w")); results.append(res)
        m = res["metrics"]
        log(f"[{task.name}] acc={res['accuracy']:.2f}\n    " + "\n    ".join(
            f"{k:16s} other={v['other_max']:.2f} dev={v['behavior_dev']:.3f} end={v['end_correct']:.2f}"
            + f" cover={v['coverage']:.2f} skips={v['skips']:.2f} jump={v['max_step']:.2f}" for k, v in m.items())
            + f"\n    geometry found from activations: {res['discovery']['activation']}"
            + f"\n    shared geometry: {res['geodesic_corr']} {res['isometry']}")
    if paused:
        log("PAUSED: run the same command again to continue"); sys.exit(3)
    json.dump({"model": be.name, "seed": getattr(be, "seed", None), "n_layers": be.n_layers, "tasks": results}, open(a.out, "w"))
    log(f"done -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
