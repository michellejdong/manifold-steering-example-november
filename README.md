# Manifold steering in the full residual space

Compares seven ways of steering a concept with known geometry (circle, interval, torus, sphere):

| key | method |
|---|---|
| `linear` | difference-of-means vector added to the natural activation |
| `pca_spline` | Goodfire-style: PCA to 64 dims, manifold through centroids, overwrite those coordinates |
| `ambient_replace` | same manifold fitted directly in the full space (no PCA), activation replaced |
| `ambient_tangent` | full-space manifold; only the base point moves, the normal offset is transported |
| `tangent_flow` | fixed steering vector projected onto the tangent space, integrated as a flow |
| `graph_geodesic` | shortest path on the kNN graph of raw activations (no fitted manifold) |
| `discovered` | no prior: neighbour graph recovered from the centroids, spline through the graph route |

## Layout
- `manifold_steering/geometry.py`   spline manifolds (1-D, tensor-product 2-D), chart-free kernel manifold on products of spheres
  (S^1, torus, S^2) with leave-one-out kernel width, projection, normal transport, behaviour manifold,
  metric comparison, relative neighbourhood graph
- `manifold_steering/steering.py`   the seven path constructions
- `manifold_steering/experiment.py` layer scan, fitting, steering, metrics (overall and per route), export
- `manifold_steering/toy.py`        multitask toy transformer: Z7, Z12, interval, torus, and walks on C60 (icosahedral group)
- `manifold_steering/hf_backend.py` any Hugging Face causal LM (hooks on the residual stream, prefix-cache fast path)
- `manifold_steering/concepts.py`   weekdays, months, clock hours, note names, zodiac, letters, numbers, rainbow, planets
- `page/`                           interactive results page (`index.html` + `data.json`)
- `results/`                        two trained seeds (`toy_s0.pt`, `toy_s1.pt`) and their result files

## Run
On an Apple-silicon Mac, `./run_mac.sh` does everything for open-weight LLMs: environment, three default models, page.
```
THREADS=2 python train_toy.py 8000 0                 # train seed 0 -> results/toy_s0.pt (about 15 min on 2 cores)
python -m manifold_steering.run --backend toy --ckpt results/toy_s0.pt --layer 3 --scan --out results/toy_s0.json
python -m manifold_steering.run --backend toy --ckpt results/toy_s0.pt --layer 3 --sweep --out results/sweep_s0.json
python -m manifold_steering.run --backend toy --ckpt results/toy_s0.pt --layer 2 --tasks torus,ball --out results/early_s0.json
python -m manifold_steering.run --backend toy --ckpt results/toy_s0.pt --layer 3 --tasks week,month,torus --manifold kernel --out results/kernel_s0.json
./run_llm.sh Qwen/Qwen2.5-1.5B-Instruct              # any Hugging Face causal LM
python facts.py                                       # every number quoted in notes.json
python build_page.py notes.json "results/toy_s0.json::Toy transformer, seed 0 (block 4 of 6)" \
       "results/toy_s1.json::Toy transformer, seed 1 (block 4 of 6)" \
       "results/early_s0.json::Seed 0, one block earlier (block 3 of 6)::early" \
       --sweep results/sweep_s0.json results/sweep_s1.json
cd page && python -m http.server 8765                 # then open http://localhost:8765
```
`--sweep` steers to targets at every distance and records scores only (Figure 2 of the page).
`--time-budget SECONDS` makes a run pause and checkpoint; the same command resumes it.
The LLM path has only been smoke-tested on a randomly initialised tiny Qwen2 (`python smoke_hf.py`).

## Page figures
1 results matrix · 2 distance sweep · 3 pipeline with layer scan · 4 method schematic · 5 sphere task ·
6 profiles along the path · 7 recovered neighbour graph · 8 activation vs behaviour distances.
`page/index.html` holds markup and styles, `page/app.js` the figures, `page/data.json` the data written by `build_page.py`.
