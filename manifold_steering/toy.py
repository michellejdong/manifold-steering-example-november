"""A small multitask transformer trained from scratch, with exactly known task geometry.

One network, shared vocabulary, five tasks.  Sequence = [TASK, a, k1, k2, '=']; the
answer is read at the last position.
    week   : Z_7      answer = a + k1 + k2  (mod 7)          -> circle
    month  : Z_12     answer = a + k1 + k2  (mod 12)         -> circle
    line   : 0..23    answer = a + k1 - k2  (kept in range)  -> interval
    torus  : Z_6xZ_6  answer = (i + k1, j + k2) mod 6        -> 2-torus
    ball   : C60      answer = a . m_k1 . m_k2  in the icosahedral rotation group
                      (60 answers = vertices of a truncated icosahedron) -> 2-sphere
Targets are neighbour-smoothed (the answer is "off by one" some of the time), the toy
analogue of neighbouring weekdays sharing probability mass in natural text.
Because the tasks share one output vocabulary, steering off the manifold can leak
probability onto *other tasks'* tokens, the analogue of an LLM emitting non-day tokens.
"""
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OFF = 12
TASKS = {  # name: (grid shape, periodic)
    "week": ((7,), (True,)),
    "month": ((12,), (True,)),
    "line": ((24,), (False,)),
    "torus": ((6, 6), (True, True)),
    "ball": ((60,), (False,)),
}
GEOMETRY = {"week": "circle", "month": "circle", "line": "line", "torus": "torus", "ball": "sphere"}


# ----------------------------- icosahedral group / C60 ------------------------------
def _rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


_ICO = None


def icosahedral():
    """The 60 rotations of the icosahedron and the buckyball they act on.

    verts[g] = R_g v0 is a simply transitive orbit, so vertices <-> group elements.
    Right multiplication g -> g s by the three elements s that move v0 to its
    neighbours walks along the edges of C60 (it is the Cayley graph of A5)."""
    global _ICO
    if _ICO is not None:
        return _ICO
    phi = (1 + 5 ** 0.5) / 2
    gens = [_rot([0, 1, phi], 2 * np.pi / 5), _rot([1, 1, 1], 2 * np.pi / 3)]
    R = [np.eye(3)]
    i = 0
    while i < len(R):
        for g in gens:
            M = R[i] @ g
            if not any(np.abs(M - Q).max() < 1e-8 for Q in R):
                R.append(M)
        i += 1
    R = np.array(R)
    assert len(R) == 60
    key = lambda M: int(np.argmin(np.abs(R - M).reshape(60, -1).max(1)))
    mul = np.array([[key(R[a] @ R[b]) for b in range(60)] for a in range(60)])
    v0 = np.array([0.0, 1.0, 3 * phi]); v0 /= np.linalg.norm(v0)
    verts = R @ v0
    D = np.linalg.norm(verts[:, None] - verts[None], axis=-1)
    edge = np.sort(D[0])[1]
    adj = (D < edge * 1.02) & (D > 1e-9)
    assert (adj.sum(1) == 3).all()
    order = np.array([next(k for k in range(1, 7) if np.abs(np.linalg.matrix_power(R[g], k) - np.eye(3)).max() < 1e-8)
                      for g in range(60)])
    nb = np.where(adj[0])[0]                     # elements s with s.v0 adjacent to v0
    s1 = int([g for g in nb if order[g] == 5][0]); s2 = int([g for g in nb if order[g] == 2][0])
    pw = [0]
    for _ in range(4):
        pw.append(int(mul[pw[-1], s1]))          # e, s1, s1^2, s1^3, s1^4
    moves = pw + [int(mul[p, s2]) for p in pw] + [int(mul[s2, s1]), int(mul[s2, pw[4]])]
    assert len(set(moves)) == 12
    # word length (graph distance from e) by breadth-first search on the Cayley graph
    dist = np.full(60, -1); dist[0] = 0; q = [0]
    while q:
        g = q.pop(0)
        for s in (s1, pw[4], s2):
            h = int(mul[g, s])
            if dist[h] < 0:
                dist[h] = dist[g] + 1; q.append(h)
    anti = int(np.argmin(np.linalg.norm(verts + verts[0], axis=1)))   # element taking v0 to -v0
    assert dist[anti] == dist.max() == 9
    mid = int(np.where(dist == 5)[0][0])
    # names: pentagon number + position on it (right cosets of <s1> are the 12 pentagons)
    names, seen, p = [None] * 60, set(), 0
    for g in range(60):
        if g in seen:
            continue
        cur = g
        for j in range(5):
            names[cur] = f"{p + 1}{'abcde'[j]}"; seen.add(cur); cur = int(mul[cur, s1])
        p += 1
    _ICO = dict(R=R, mul=mul, verts=verts, adj=adj, moves=moves, s1=s1, s2=s2, dist=dist,
                anti=anti, mid=mid, near=pw[2], names=names)
    return _ICO


def task_adjacency(name):
    """Neighbour graph of the answers (the concept's true geometry)."""
    shape, periodic = TASKS[name]
    n = int(np.prod(shape))
    A = np.zeros((n, n), bool)
    if name == "ball":
        return icosahedral()["adj"].copy()
    if len(shape) == 1:
        for i in range(n):
            j = i + 1
            if j < n or periodic[0]:
                A[i, j % n] = A[j % n, i] = True
        return A
    n1, n2 = shape
    for i in range(n1):
        for j in range(n2):
            a = i * n2 + j
            for b in (((i + 1) % n1) * n2 + j, i * n2 + (j + 1) % n2):
                A[a, b] = A[b, a] = True
    return A


def task_face_adjacency(name):
    """Answers that share a face of the concept's cell structure (unit squares of the
    torus grid; pentagons and hexagons of C60), in addition to graph neighbours.  A
    geodesic on a 2-D manifold may cross a face, so this is the right notion of 'next
    to each other' when judging whether a path skips answers.  1-D concepts: neighbours."""
    A = task_adjacency(name)
    shape, _ = TASKS[name]
    F = A.copy()
    if name == "torus":
        n1, n2 = shape
        for i in range(n1):
            for j in range(n2):
                sq = [i * n2 + j, ((i + 1) % n1) * n2 + j, i * n2 + (j + 1) % n2, ((i + 1) % n1) * n2 + (j + 1) % n2]
                for a in sq:
                    for b in sq:
                        F[a, b] = a != b
    elif name == "ball":
        nb = [np.where(A[v])[0].tolist() for v in range(len(A))]
        faces = set()

        def walk(path, L):
            if len(path) == L:
                if path[0] in nb[path[-1]]:
                    faces.add(frozenset(path))
                return
            for w in nb[path[-1]]:
                if w not in path:
                    walk(path + [w], L)

        for v in range(len(A)):
            walk([v], 5); walk([v], 6)
        assert sorted(np.bincount([len(f) for f in faces])[5:].tolist()) == [12, 20]
        for f in faces:
            f = list(f)
            for a in f:
                for b in f:
                    F[a, b] = a != b
    return F


def vocab_layout():
    off = {}
    pos = 0
    off["task"] = pos; pos += len(TASKS)
    off["offset"] = pos; pos += N_OFF
    off["eq"] = pos; pos += 1
    for name, (shape, _) in TASKS.items():
        off[name] = pos; pos += int(np.prod(shape))
    off["size"] = pos
    return off


V = vocab_layout()


def _smooth_1d(n, ans, periodic, eps):
    p = np.zeros(n)
    p[ans] += 1 - 2 * eps
    for s in (-1, 1):
        j = ans + s
        if periodic:
            p[j % n] += eps
        elif 0 <= j < n:
            p[j] += eps
        else:
            p[ans] += eps
    return p


def build_dataset(eps1=0.15, eps2=0.10):
    """All sequences of all tasks.  Returns dict name -> (X tokens, class idx, target dist over task tokens)."""
    data = {}
    ico = icosahedral()
    for ti, (name, (shape, periodic)) in enumerate(TASKS.items()):
        X, cls, tgt = [], [], []
        n_val = int(np.prod(shape))
        for a, k1, k2 in itertools.product(range(n_val), range(N_OFF), range(N_OFF)):
            if name in ("week", "month"):
                ans = (a + k1 + k2) % shape[0]
                p = _smooth_1d(shape[0], ans, True, eps1)
            elif name == "line":
                ans = a + k1 - k2
                if not (0 <= ans < shape[0]):
                    continue
                p = _smooth_1d(shape[0], ans, False, eps1)
            elif name == "torus":
                i, j = divmod(a, shape[1])
                ai, aj = (i + k1) % shape[0], (j + k2) % shape[1]
                ans = ai * shape[1] + aj
                p = np.outer(_smooth_1d(shape[0], ai, True, eps2), _smooth_1d(shape[1], aj, True, eps2)).ravel()
            else:                                           # ball: walk on C60
                ans = int(ico["mul"][ico["mul"][a, ico["moves"][k1]], ico["moves"][k2]])
                p = np.zeros(60); p[ans] = 1 - 3 * eps2; p[ico["adj"][ans]] = eps2
            X.append([V["task"] + ti, V[name] + a, V["offset"] + k1, V["offset"] + k2, V["eq"]])
            cls.append(ans)
            tgt.append(p)
        data[name] = (np.array(X), np.array(cls), np.array(tgt, dtype=np.float32))
    return data


class Block(nn.Module):
    def __init__(self, d, heads, attn=True):
        super().__init__()
        self.has_attn = attn
        self.ln2 = nn.LayerNorm(d)
        if attn:
            self.ln1 = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        if self.has_attn:
            h = self.ln1(x)
            x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))

    def forward_last(self, x):
        """Same computation, but only for the last position (B, L, d) -> (B, 1, d).
        The last token may attend to everything, so no mask is needed."""
        y = x[:, -1:, :]
        if self.has_attn:
            h = self.ln1(x)
            y = y + self.attn(h[:, -1:, :], h, h, need_weights=False)[0]
        return y + self.mlp(self.ln2(y))


class ToyTransformer(nn.Module):
    def __init__(self, vocab=V["size"], d=128, layers=6, attn_layers=2, aux_layer=3, heads=4, seq=5):
        """Blocks 0..attn_layers-1 have attention; later blocks are MLP-only, so from
        block attn_layers-1 onward the last-token residual alone determines the output
        (as in the late layers of an LLM, where the answer token is processed locally).
        A linear probe on block `aux_layer` is trained with the same targets (deep
        supervision), so the answer is already organised there and two more nonlinear
        blocks still sit between the intervention site and the output."""
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads, attn=i < attn_layers) for i in range(layers)])
        self.attn_layers = attn_layers
        self.ln_f, self.unembed = nn.LayerNorm(d), nn.Linear(d, vocab)
        self.aux_layer, self.ln_aux, self.probe = aux_layer, nn.LayerNorm(d), nn.Linear(d, vocab)
        self.register_buffer("mask", torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1))

    def forward(self, x, layer=None, replace=None, aux=False, full=False):
        """Logits at the last position.  If `layer` is given, also return the residual
        stream after block `layer` at the last position; `replace` overwrites it.
        Only the last position is read out, so after the final attention block the
        computation is carried for that position alone (`full=True` disables this
        shortcut; the two paths give identical results)."""
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        cap, aux_logits = None, None
        for i, blk in enumerate(self.blocks):
            if full or i < self.attn_layers - 1:
                h = blk(h, self.mask)
            else:
                h = blk.forward_last(h)
            if layer == i:
                if replace is not None:
                    h = h.clone()
                    h[:, -1, :] = replace
                cap = h[:, -1, :]
            if aux and i == self.aux_layer:
                aux_logits = self.probe(self.ln_aux(h[:, -1, :]))
        logits = self.unembed(self.ln_f(h[:, -1, :]))
        if aux:
            return logits, aux_logits
        return (logits, cap) if layer is not None else logits


def make_split(data, seed, holdout=0.15):
    rng = np.random.default_rng(seed)
    return {name: rng.random(len(X)) < holdout for name, (X, _, _) in data.items()}


def train(path, steps=8000, seed=0, lr=1e-3, wd=0.3, batch=640, resume=False, log=print):
    """Task-balanced batches; warm-up, constant, then a linear decay over the last quarter.
    A checkpoint with optimiser state is written at every evaluation, so a run can be
    extended by calling again with a larger `steps` and resume=True."""
    torch.manual_seed(seed)
    data = build_dataset()
    split = make_split(data, seed)
    names = list(data)
    Xtr, Ttr = {}, {}
    for name, (X, cls, tgt) in data.items():
        full = np.zeros((len(X), V["size"]), dtype=np.float32)
        full[:, V[name]:V[name] + tgt.shape[1]] = tgt
        Xtr[name] = torch.tensor(X[~split[name]]); Ttr[name] = torch.tensor(full[~split[name]])
    model = ToyTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    start = 0
    if resume:
        blob = torch.load(path, weights_only=False)
        model.load_state_dict(blob["state"]); start = blob["step"] + 1
        if "opt" in blob:                                # shipped checkpoints carry weights only
            opt.load_state_dict(blob["opt"])
        torch.manual_seed(seed * 1000 + start)

    def lr_at(s):
        if s < 300:
            return lr * (s + 1) / 300
        cut = int(0.75 * steps)
        return lr if s < cut else lr * (1 - 0.9 * (s - cut) / max(1, steps - cut))

    per = batch // len(names)
    for step in range(start, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = {n: torch.randint(0, len(Xtr[n]), (per,)) for n in names}
        xb = torch.cat([Xtr[n][idx[n]] for n in names]); tb = torch.cat([Ttr[n][idx[n]] for n in names])
        lg, lg_aux = model(xb, aux=True)
        loss = -(tb * (F.log_softmax(lg, -1) + F.log_softmax(lg_aux, -1))).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == steps:
            model.eval(); msg = [f"step {step} loss {loss.item():.4f}"]
            with torch.no_grad():
                for name, (X, cls, tgt) in data.items():
                    te = split[name]
                    pr = model(torch.tensor(X[te])).argmax(-1).numpy() - V[name]
                    msg.append(f"{name} {np.mean(pr == cls[te]):.3f}")
            log(" | ".join(msg)); model.train()
            torch.save({"state": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "split": split, "seed": seed}, path)
    return model
