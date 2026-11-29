"""Print every number the write-up may quote.  usage: summarize.py [--routes] files..."""
import json, sys
keys = ["end_correct", "coverage", "skips", "max_step", "other_max", "behavior_dev", "start_shift", "norm_min_ratio"]
show_routes = "--routes" in sys.argv
for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
    r = json.load(open(f)); print("=" * 20, f, r["model"])
    for t in r["tasks"]:
        print(f"\n[{t['task']}] L{t['layer']} acc={t['accuracy']:.3f} kind={t['manifold_kind']} offset/spacing={t['offset_norm_over_spacing']:.2f} floor={t.get('behavior_dev_natural', float('nan')):.3f} traj={t['n_eval_traj']} var3_act={sum(t['viz']['var_act']):.2f}")
        d = t["discovery"]
        print("   discovery used", d["activation"], "| raw", d.get("activation_raw"), "| beh", d["behavior"])
        print("   geo", {k: round(v, 3) for k, v in t["geodesic_corr"].items()}, "iso", {k: round(v, 3) for k, v in t["isometry"].items()})
        if t.get("layer_scan"):
            print("   scan", [(s["layer"], round(s["patch"], 2), round(s["between"], 2)) for s in t["layer_scan"]])
        scopes = [("ALL", t["metrics"])]
        for ro in t["routes"]:
            if show_routes or ro["hard"]:
                scopes.append((f"route {ro['label']} (n={ro['n']}, hard={ro['hard']}, steps={ro['graph_steps']:.1f})", t["metrics_by_route"][ro["label"]]["mean"]))
        for scope, src in scopes:
            print("  ", scope)
            for m, v in src.items():
                print("     %-16s" % m, " ".join(f"{k[:9]}={v[k]:.3f}" for k in keys))
