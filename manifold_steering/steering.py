"""Steering paths in activation space.  Every method returns an array (T, d) of
replacement activations for the residual stream at one layer / last token."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree, shortest_path
from .geometry import SplineManifold, transport_normal, relative_neighbourhood_graph

METHODS = ["linear", "pca_spline", "ambient_replace", "ambient_tangent", "tangent_flow",
           "graph_geodesic", "discovered"]
METHOD_LABELS = {
    "linear": "Linear (difference of means)",
    "pca_spline": "PCA + manifold, replace (Goodfire-style)",
    "ambient_replace": "Full-space manifold, replace",
    "ambient_tangent": "Full-space manifold, offset transported",
    "tangent_flow": "Steering vector projected onto tangent",
    "graph_geodesic": "Graph geodesic over raw activations",
    "discovered": "Discovered geometry (no prior)",
}


def linear_path(h, c_src, c_tgt, T):
    """h + t (c_tgt - c_src): classic difference-of-means steering from the natural state."""
    t = np.linspace(0.0, 1.0, T)[:, None]
    return h[None, :] + t * (c_tgt - c_src)[None, :]


class PCAManifold:
    """Goodfire-style: reduce to k principal components, fit the manifold through the
    reduced centroids, and overwrite those k coordinates; the orthogonal complement of
    the natural activation is kept."""

    def __init__(self, H_fit, C_flat, factory, k=64):
        self.mu = H_fit.mean(0)
        _, _, Vt = np.linalg.svd(H_fit - self.mu, full_matrices=False)
        self.k = int(min(k, Vt.shape[0]))
        self.V = Vt[: self.k]                                     # (k, d)
        self.man = factory((C_flat - self.mu) @ self.V.T)

    def path(self, h, u_src, u_tgt, T):
        z = self.man.point(self.man.chart_path(u_src, u_tgt, T))
        hc = h - self.mu
        perp = hc - (hc @ self.V.T) @ self.V
        return self.mu[None, :] + perp[None, :] + z @ self.V


def ambient_path(man, h, u_tgt, T, keep_offset=True):
    """Full-space manifold steering with NO dimension reduction.

    1. project the natural activation onto the manifold:  u0 = argmin |h - gamma(u)|
    2. split  h = gamma(u0) + r   with r normal to the manifold
    3. move the base point along the chart path u0 -> u_tgt (a straight line in a spline
       chart, a great circle on a sphere)
    4. keep_offset=True : carry r along by normal-bundle transport (everything the
       prompt encodes off the manifold is preserved)
       keep_offset=False: drop r (pure replacement by on-manifold points)
    """
    u0 = man.project(h[None, :])
    r = h - man.point(u0)[0]
    U = man.chart_path(u0, np.atleast_2d(u_tgt), T)
    base = man.point(U)
    if not keep_offset:
        return base, U
    return base + transport_normal(man, U, r), U


def tangent_flow_path(man, h, v, T, total_time=1.0, substeps=8):
    """Literal 'project the steering direction onto the manifold':
        dh/dt = P_T(h) v ,   P_T = orthogonal projector onto the tangent space,
    integrated in chart coordinates (du/dt = J^+ v) for t in [0, 1], the same budget as
    linear steering, with the normal offset transported.  Its arc length is at most |v|,
    the chord, so on a curved manifold it stops short of the target, and it stalls
    wherever v becomes normal to the manifold."""
    u = man.project(h[None, :])
    r = h - man.point(u)[0]
    dt = total_time / ((T - 1) * substeps)
    U = [u[0].copy()]
    for _ in range(T - 1):
        for _ in range(substeps):
            _, coef = man.tangent_projector_apply(u, v[None, :])
            u = man.flow_step(u, coef, dt)
        U.append(u[0].copy())
    U = np.array(U)
    return man.point(U) + transport_normal(man, U, r), U


def _resample(pts, T):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.concatenate([[True], seg > 1e-12])]
    if len(pts) == 1:
        return np.repeat(pts, T, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    q = np.linspace(0.0, s[-1], T)
    j = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(pts) - 2)
    w = ((q - s[j]) / (s[j + 1] - s[j]))[:, None]
    return pts[j] * (1 - w) + pts[j + 1] * w


class GraphGeodesic:
    """Non-parametric alternative: shortest path on the k-nearest-neighbour graph of the
    raw activations (Euclidean edges in the full space, plus a minimum spanning tree so
    the graph is connected), ending at the target centroid."""

    def __init__(self, H_fit, C_flat, k=8):
        self.nodes = np.vstack([H_fit, C_flat]).astype(np.float64)
        self.n_data, self.n_cls = len(H_fit), len(C_flat)
        sq = (self.nodes ** 2).sum(1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * self.nodes @ self.nodes.T, 0)
        np.fill_diagonal(D2, np.inf)
        nn = np.argsort(D2, axis=1)[:, :k]
        rows = np.repeat(np.arange(len(self.nodes)), k)
        W = csr_matrix((np.sqrt(D2[rows, nn.ravel()]), (rows, nn.ravel())), shape=D2.shape)
        # class clusters are usually disconnected in a pure kNN graph (there is no data
        # between discrete concept values); a minimum spanning tree guarantees connectivity
        D = np.sqrt(np.where(np.isfinite(D2), D2, 0.0))
        mst = minimum_spanning_tree(D)
        self.W = W.maximum(W.T).maximum(mst).maximum(mst.T)
        self.k = k
        src = self.n_data + np.arange(self.n_cls)
        self.dist, self.pred = dijkstra(self.W, directed=False, indices=src, return_predecessors=True)

    def path(self, h, tgt_cls, T):
        d = np.linalg.norm(self.nodes - h[None, :], axis=1)
        cand = np.argsort(d)[: self.k]
        node = cand[np.argmin(d[cand] + self.dist[tgt_cls, cand])]
        pts, guard = [h], 0
        while node >= 0 and guard < len(self.nodes):
            pts.append(self.nodes[node])
            if node == self.n_data + tgt_cls:
                break
            node = self.pred[tgt_cls, node]
            guard += 1
        return _resample(np.array(pts), T)


class DiscoveredGeometry:
    """Steering with no prior about the concept's shape.

    1. Discover the neighbour structure from the class centroids alone, with the
       relative neighbourhood graph (it recovers a cycle for a circle, the grid for a
       torus, the C60 edges for a buckyball when the geometry is clean).  Where a
       manifold folds back near itself the graph gains shortcut edges, so edges longer
       than `max_ratio` times the local nearest-neighbour spacing are dropped; minimum-
       spanning-tree edges are always kept, so the graph stays connected.
    2. Route: shortest path through that graph from the centroid nearest to the natural
       activation to the target centroid.
    3. Path: a natural cubic spline through the route's centroids in the full space,
       with the natural activation's off-manifold offset transported along it.
    """

    def __init__(self, C_flat, max_ratio=1.5):
        self.C = np.asarray(C_flat, dtype=np.float64)
        self.A_raw, D = relative_neighbourhood_graph(self.C)
        nn = np.where(np.eye(len(D), dtype=bool), np.inf, D).min(1)
        mst = minimum_spanning_tree(D).toarray() > 0
        self.ratio = D / np.maximum(nn[:, None], nn[None, :])       # edge length / local spacing
        keep = D <= max_ratio * np.maximum(nn[:, None], nn[None, :])
        self.A = self.A_raw & (keep | mst | mst.T) if max_ratio else self.A_raw
        self.dist, self.pred = shortest_path(csr_matrix(np.where(self.A, D, 0.0)), directed=False,
                                             return_predecessors=True)

    def route(self, s, t):
        out = [t]
        while out[-1] != s:
            p = self.pred[s, out[-1]]
            if p < 0:
                return [s, t]
            out.append(int(p))
        return out[::-1]

    def path(self, h, tgt_cls, T):
        s = int(np.argmin(np.linalg.norm(self.C - h[None, :], axis=1)))
        idx = self.route(s, int(tgt_cls))
        if len(idx) < 2:
            return np.repeat(h[None, :], T, axis=0), idx
        man = SplineManifold(self.C[idx], (False,))
        return ambient_path(man, h, np.array([float(len(idx) - 1)]), T)[0], idx
