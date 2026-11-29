"""Model backends.  A backend exposes
    collect(task, layer)            -> H (N, d) residuals at the last token, P (N, n+1)
    steer(task, i, layer, vecs)     -> P (M, n+1) outputs with the residual replaced
P holds the probabilities of the n concept tokens plus one 'other' column."""
from dataclasses import dataclass, field
import numpy as np
import torch


@dataclass
class TaskData:
    name: str
    label: str
    geometry: str            # 'circle' | 'line' | 'torus' | 'sphere'
    shape: tuple
    periodic: tuple
    class_names: list
    cls: np.ndarray          # (N,) flattened class index of the correct answer
    held_out: np.ndarray     # (N,) bool: not used for fitting, used for steering tests
    prompts: object = None   # backend-specific
    adjacency: np.ndarray = None   # (n, n) bool: the concept's true neighbour graph
    face_adjacency: np.ndarray = None   # (n, n) bool: neighbours or on a common face (2-D concepts)
    routes: list = None      # [{label, tgt (n,) int with -1 = not available, hard}]
    coords: np.ndarray = None      # reference coordinates (sphere geometry only)
    meta: dict = field(default_factory=dict)


def grid_adjacency(shape, periodic):
    n = int(np.prod(shape))
    A = np.zeros((n, n), bool)
    idx = np.arange(n).reshape(shape)
    for ax in range(len(shape)):
        nxt = np.roll(idx, -1, axis=ax)
        a, b = idx, nxt
        if not periodic[ax]:
            sl = [slice(None)] * len(shape); sl[ax] = slice(0, shape[ax] - 1)
            a, b = idx[tuple(sl)], nxt[tuple(sl)]
        A[a.ravel(), b.ravel()] = A[b.ravel(), a.ravel()] = True
    np.fill_diagonal(A, False)
    return A


def grid_routes(geometry, shape, periodic):
    """Three steering routes per concept; the last is the long-range 'hard' one."""
    n = int(np.prod(shape))
    if geometry == "torus":
        n1, n2 = shape
        deltas = [((max(1, n1 // 3), 0), False), ((0, -max(1, n2 // 3)), False), ((n1 // 2, n2 // 2), True)]
    elif geometry == "circle":
        table = {4: [(1, False), (-1, False), (2, True)], 7: [(2, False), (3, True), (-3, True)],
                 12: [(3, False), (-4, False), (6, True)]}
        deltas = [((d,), h) for d, h in table.get(n, [(max(1, n // 4), False), (-max(1, n // 3), False), (n // 2, True)])]
    else:
        deltas = [((max(1, round(0.17 * n)),), False), ((-max(1, round(0.25 * n)),), False),
                  ((max(2, round(0.67 * n)),), True)]
    routes = []
    for delta, hard in deltas:
        tgt = np.full(n, -1)
        for c in range(n):
            co = np.unravel_index(c, shape); out = []
            for a, (x, dlt) in enumerate(zip(co, delta)):
                v = x + dlt
                if periodic[a]:
                    v %= shape[a]
                elif not (0 <= v < shape[a]):
                    out = None; break
                out.append(int(v))
            if out is not None:
                tgt[c] = np.ravel_multi_index(out, shape)
        label = f"{delta[0]:+d}" if len(delta) == 1 else "(" + ", ".join(f"{x:+d}" for x in delta) + ")"
        routes.append({"label": label, "tgt": tgt, "hard": hard})
    return routes


def _shift_route(shape, periodic, delta):
    n = int(np.prod(shape))
    tgt = np.full(n, -1)
    for c in range(n):
        co = np.unravel_index(c, shape); out = []
        for a, (x, dlt) in enumerate(zip(co, delta)):
            v = x + dlt
            if periodic[a]:
                v %= shape[a]
            elif not (0 <= v < shape[a]):
                out = None; break
            out.append(int(v))
        if out is not None:
            tgt[c] = np.ravel_multi_index(out, shape)
    return tgt


def grid_sweep_routes(geometry, shape, periodic):
    """Targets at every distance from the start, for the distance-sweep figure."""
    n = int(np.prod(shape))
    if geometry == "torus":
        deltas = [((d, d), d, f"(+{d}, +{d})") for d in range(1, min(shape) // 2 + 1)]
    elif geometry == "circle":
        deltas = [((d,), d, f"+{d}") for d in range(1, n // 2 + 1)]
    else:
        ds = sorted(set(list(range(1, min(n - 1, 8) + 1)) + list(range(10, int(0.85 * n) + 1, 2))))
        deltas = [((d,), d, f"+{d}") for d in ds]
    return [{"label": lab, "tgt": _shift_route(shape, periodic, delta), "hard": False, "x": x}
            for delta, x, lab in deltas]


class ToyBackend:
    def __init__(self, ckpt):
        from .toy import ToyTransformer, build_dataset, TASKS, GEOMETRY, V, icosahedral, task_adjacency, task_face_adjacency
        blob = torch.load(ckpt, weights_only=False)
        self.model = ToyTransformer(); self.model.load_state_dict(blob["state"]); self.model.eval()
        self.split, self.data, self.TASKS, self.V, self.GEOMETRY = blob["split"], build_dataset(), TASKS, V, GEOMETRY
        self.n_layers = len(self.model.blocks)
        self.seed = blob.get("seed", 0)
        self.name = f"Toy transformer, seed {self.seed}"
        self._ico, self._adj, self._face = icosahedral(), task_adjacency, task_face_adjacency

    def tasks(self):
        ico = self._ico
        names = {"week": [f"d{i}" for i in range(7)], "month": [f"m{i}" for i in range(12)],
                 "line": [str(i) for i in range(24)],
                 "torus": [f"({i},{j})" for i in range(6) for j in range(6)], "ball": list(ico["names"])}
        labels = {"week": "Z7 addition (circle)", "month": "Z12 addition (circle)",
                  "line": "Bounded addition 0..23 (interval)", "torus": "Z6 x Z6 addition (torus)",
                  "ball": "Walks on C60, icosahedral group (sphere)"}
        out = []
        for name, (shape, periodic) in self.TASKS.items():
            X, cls, _ = self.data[name]
            geom = self.GEOMETRY[name]
            if name == "ball":
                routes = [{"label": lab, "tgt": ico["mul"][:, g].copy(), "hard": hard} for lab, g, hard in
                          [("2 steps", ico["near"], False), ("5 steps", ico["mid"], False),
                           ("antipode, 9 steps", ico["anti"], True)]]
                coords = ico["verts"].copy()
            else:
                routes, coords = grid_routes(geom, shape, periodic), None
            out.append(TaskData(name, labels[name], geom, shape, periodic, names[name], cls, self.split[name],
                                prompts=torch.tensor(X), adjacency=self._adj(name),
                                face_adjacency=self._face(name), routes=routes, coords=coords))
        return out

    def sweep_routes(self, task):
        if task.name != "ball":
            return grid_sweep_routes(task.geometry, task.shape, task.periodic)
        ico = self._ico
        ang = np.degrees(np.arccos(np.clip(ico["verts"] @ ico["verts"][0], -1, 1)))   # angle of g.v0 from v0
        routes = []
        for d in range(1, int(ico["dist"].max()) + 1):
            els = np.where(ico["dist"] == d)[0]
            g = int(els[np.argmin(np.abs(ang[els] - ang[els].mean()))])               # a typical element at this distance
            routes.append({"label": f"{d} step" + ("s" if d > 1 else ""), "tgt": ico["mul"][:, g].copy(), "hard": False, "x": d,
                           "angle": float(ang[g])})
        return routes

    def _probs(self, logits, task):
        p = torch.softmax(logits, -1)
        lo = self.V[task.name]; n = int(np.prod(task.shape))
        pc = p[:, lo:lo + n]
        return torch.cat([pc, (1 - pc.sum(-1, keepdim=True)).clamp(min=0)], -1).numpy()

    @torch.no_grad()
    def collect(self, task, layer):
        logits, h = self.model(task.prompts, layer=layer)
        return h.numpy(), self._probs(logits, task)

    @torch.no_grad()
    def steer(self, task, i, layer, vecs):
        x = task.prompts[i:i + 1].repeat(len(vecs), 1)
        logits, _ = self.model(x, layer=layer, replace=torch.tensor(vecs))
        return self._probs(logits, task)
