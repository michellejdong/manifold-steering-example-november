"""Every number quoted in notes.json, pulled from results/toy_s0.json and results/toy_s1.json."""
import json
R = [json.load(open(f"results/toy_s{s}.json")) for s in (0, 1)]
T = lambda r, name: [t for t in r["tasks"] if t["task"] == name][0]
def rng(vals, f="{:.3f}"):
    return f.format(min(vals)) + " to " + f.format(max(vals))
def hard(t):
    lab = [ro["label"] for ro in t["routes"] if ro["hard"]][-1]
    return lab, t["metrics_by_route"][lab]["mean"]
print("== hard routes: linear vs ambient_tangent vs ambient_replace vs discovered")
for name in ("week", "month", "line", "torus", "ball"):
    for k in ("end_correct", "coverage", "skips", "max_step", "other_max", "behavior_dev", "norm_min_ratio"):
        row = {m: [hard(T(r, name))[1][m][k] for r in R] for m in ("linear", "ambient_tangent", "ambient_replace", "pca_spline", "discovered", "graph_geodesic", "tangent_flow")}
        print(f"  {name:6s} {hard(T(R[0], name))[0]:>18s} {k:15s}", " | ".join(f"{m[:11]} {v[0]:.3f}/{v[1]:.3f}" for m, v in row.items()))
print("== all routes")
for name in ("week", "month", "line", "torus", "ball"):
    for k in ("end_correct", "coverage", "behavior_dev", "start_shift", "other_max", "max_step", "norm_min_ratio"):
        row = {m: [T(r, name)["metrics"][m][k] for r in R] for m in ("linear", "ambient_tangent", "ambient_replace", "pca_spline", "discovered", "graph_geodesic", "tangent_flow")}
        print(f"  {name:6s} {k:15s}", " | ".join(f"{m[:11]} {v[0]:.3f}/{v[1]:.3f}" for m, v in row.items()))
print("== geometry")
for name in ("week", "month", "line", "torus", "ball"):
    ts = [T(r, name) for r in R]
    print(f"  {name:6s} floor", [round(t["behavior_dev_natural"], 3) for t in ts], "offset", [round(t["offset_norm_over_spacing"], 2) for t in ts],
          "manifold_r", [round(t["geodesic_corr"]["manifold_r"], 3) for t in ts], "linear_r", [round(t["geodesic_corr"]["linear_r"], 3) for t in ts],
          "scale_cv", [round(t["isometry"]["scale_cv"], 3) for t in ts], "aniso", [round(t["isometry"].get("anisotropy_median", 0), 3) for t in ts],
          "raw edges", [(t["discovery"]["activation_raw"]["edges_found"], t["discovery"]["activation_raw"]["edges_true"]) for t in ts],
          "used edges", [(t["discovery"]["activation"]["edges_found"], round(t["discovery"]["activation"]["precision"], 2), round(t["discovery"]["activation"]["recall"], 2)) for t in ts],
          "n_traj", [t["n_eval_traj"] for t in ts], "acc", [round(t["accuracy"], 3) for t in ts])
ks = ["end_correct", "coverage", "skips", "max_step", "other_max", "behavior_dev"]
print("== max |PCA - full-space replace| over concepts, seeds, metrics:", max(abs(T(r, n)["metrics"]["pca_spline"][k] - T(r, n)["metrics"]["ambient_replace"][k]) for r in R for n in ("week", "month", "line", "torus", "ball") for k in ks))
print("== max |offset - replace| on four non-sphere concepts:", max(abs(T(r, n)["metrics"]["ambient_tangent"][k] - T(r, n)["metrics"]["ambient_replace"][k]) for r in R for n in ("week", "month", "line", "torus") for k in ks))
