"""Manifolds through class centroids, fitted directly in the ambient space.

Every manifold here is *linear in the centroids*:
    gamma(u) = sum_i B_i(u) c_i ,   sum_i B_i(u) = 1 ,
with cardinal functions B_i that depend only on the concept's geometry (a cubic spline
for an interval, circle or torus chart; a kernel interpolant for a sphere, which has
no global chart).  So the manifold lives in the affine hull of the centroids, and every
quantity we need (nearest point, tangent, arc length) can be computed from the small
Gram matrix  G = C C^T  and the products  C h.  No PCA is required, and the fit is
exactly equivariant under any affine map of activation space.

All manifold classes share one interface:
    weights(U), point(U), jacobian(U), wrap(U), project(H), tangent_projector_apply(U, V),
    chart_path(U0, U1, T), flow_step(U, coef, dt), dense_chart(), knot_coords()
"""
import numpy as np
from scipy.interpolate import CubicSpline


class _Axis:
    """Cardinal cubic-spline basis on integer knots 0..n-1 (periodic or natural)."""

    def __init__(self, n, periodic):
        self.n, self.periodic = n, periodic
        eye = np.eye(n)
        if periodic:
            self.cs = CubicSpline(np.arange(n + 1), np.vstack([eye, eye[:1]]), bc_type="periodic")
            self.lo, self.hi = 0.0, float(n)
        else:
            self.cs = CubicSpline(np.arange(n), eye, bc_type="natural")
            self.lo, self.hi = 0.0, float(n - 1)

    def wrap(self, u):
        u = np.asarray(u, dtype=np.float64)
        return np.mod(u, self.n) if self.periodic else np.clip(u, self.lo, self.hi)

    def basis(self, u, der=0):
        return self.cs(self.wrap(u), der)  # (m, n)

    def delta(self, u_from, u_to):
        """Signed displacement in chart coordinates (shortest way round if periodic)."""
        d = np.asarray(u_to, dtype=np.float64) - np.asarray(u_from, dtype=np.float64)
        if self.periodic:
            d = np.mod(d + self.n / 2.0, self.n) - self.n / 2.0
        return d

    def grid(self, per_knot):
        m = int(round((self.hi - self.lo) * per_knot))
        if self.periodic:
            return np.linspace(self.lo, self.hi, m, endpoint=False)
        return np.linspace(self.lo, self.hi, m + 1)


class _ManifoldBase:
    """Shared machinery: everything below needs only weights(), jacobian() and the chart ops."""

    def point(self, U):
        return self.weights(U) @ self.C

    def _grid(self):
        if getattr(self, "_grid_cache", None) is None:
            Ug = self.dense_chart()
            Wg = self.weights(Ug)                                   # (g, N)
            q = np.einsum("gn,gn->g", Wg @ self.G, Wg)              # |gamma|^2 on the grid
            self._grid_cache = (Ug, Wg, q)
        return self._grid_cache

    def project(self, H, newton=6):
        """Nearest-point chart coordinates for each row of H (m, d), via the Gram matrix."""
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        Ug, Wg, q = self._grid()
        CH = H @ self.C.T                                           # (m, N)
        U = Ug[np.argmin(q[None, :] - 2.0 * CH @ Wg.T, axis=1)].copy()
        for _ in range(newton):                                     # Gauss-Newton refinement
            J = self.jacobian(U)                                    # (m, d, k)
            res = H - self.point(U)
            JtJ = np.einsum("mda,mdb->mab", J, J) + 1e-9 * np.eye(self.k)
            step = np.linalg.solve(JtJ, np.einsum("mda,md->ma", J, res)[..., None])[..., 0]
            U = self.flow_step(U, step, 1.0)
        return U

    def tangent_projector_apply(self, U, V):
        """Project ambient vectors V (m, d) onto the tangent space at chart points U."""
        J = self.jacobian(U)
        JtJ = np.einsum("mda,mdb->mab", J, J) + 1e-9 * np.eye(self.k)
        coef = np.linalg.solve(JtJ, np.einsum("mda,md->ma", J, V)[..., None])[..., 0]
        return np.einsum("mda,ma->md", J, coef), coef               # tangent part, chart velocity

    def path_length(self, U_path):
        P = self.point(U_path)
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


class SplineManifold(_ManifoldBase):
    """k-dimensional (k = 1 or 2) tensor-product spline through a grid of centroids.

    C : array of shape (n1, d) or (n1, n2, d)  -- centroids in any ambient space
    periodic : tuple of bools, one per intrinsic axis
    """

    def __init__(self, C, periodic):
        C = np.asarray(C, dtype=np.float64)
        self.k = C.ndim - 1
        assert self.k in (1, 2)
        self.shape = C.shape[:-1]
        self.d = C.shape[-1]
        self.C = C.reshape(-1, self.d)                 # (N, d)
        self.G = self.C @ self.C.T                     # (N, N) Gram matrix
        self.axes = [_Axis(n, p) for n, p in zip(self.shape, periodic)]

    def weights(self, U, der=None):
        """W such that points = W @ C.  U: (m, k).  der: tuple of derivative orders."""
        U = np.atleast_2d(np.asarray(U, dtype=np.float64))
        der = der or (0,) * self.k
        if self.k == 1:
            return self.axes[0].basis(U[:, 0], der[0])
        B1 = self.axes[0].basis(U[:, 0], der[0])
        B2 = self.axes[1].basis(U[:, 1], der[1])
        return (B1[:, :, None] * B2[:, None, :]).reshape(len(U), -1)

    def dweights(self, U):
        """(m, N, k) derivatives of the cardinal weights along the chart axes."""
        ders = [(1,)] if self.k == 1 else [(1, 0), (0, 1)]
        return np.stack([self.weights(U, d) for d in ders], axis=-1)

    def jacobian(self, U):
        """(m, d, k) tangent vectors d gamma / d u_a."""
        return np.einsum("mna,nd->mda", self.dweights(U), self.C)

    def wrap(self, U):
        U = np.atleast_2d(np.asarray(U, dtype=np.float64))
        return np.stack([ax.wrap(U[:, a]) for a, ax in enumerate(self.axes)], axis=1)

    def delta(self, U_from, U_to):
        U_from, U_to = np.atleast_2d(U_from), np.atleast_2d(U_to)
        return np.stack([ax.delta(U_from[:, a], U_to[:, a]) for a, ax in enumerate(self.axes)], axis=1)

    def chart_path(self, U0, U1, T):
        """Straight line in chart coordinates (the shortest way round on periodic axes)."""
        U0 = np.atleast_2d(np.asarray(U0, float))
        return U0 + np.linspace(0.0, 1.0, T)[:, None] * self.delta(U0, U1)

    def flow_step(self, U, coef, dt):
        return self.wrap(np.atleast_2d(U) + dt * coef)

    def dense_chart(self, per_knot=None):
        per_knot = per_knot or (24 if self.k == 1 else 10)
        gs = [ax.grid(per_knot) for ax in self.axes]
        if self.k == 1:
            return gs[0][:, None]
        A, B = np.meshgrid(gs[0], gs[1], indexing="ij")
        return np.stack([A.ravel(), B.ravel()], axis=1)

    def knot_coords(self):
        return np.stack(np.unravel_index(np.arange(len(self.C)), self.shape), axis=1).astype(np.float64)


class SphereProductManifold(_ManifoldBase):
    """Chart-free manifold over a product of unit spheres (S^1, S^1 x S^1, S^2, ...).

    X : (N, p) reference coordinates of the classes, e.g. unit vectors on S^2 (p = 3,
        factors = (3,)) or (cos a, sin a, cos b, sin b) on a torus (factors = (2, 2)).
    gamma(x) = sum_i B_i(x) c_i with B the cardinal functions of a Gaussian RBF
    interpolant plus a constant term, so sum_i B_i = 1 and gamma interpolates the
    centroids.  A sphere has no global chart, so points are carried as unit vectors,
    paths between them are great circles, and tangent vectors use a local frame.
    """

    CANDIDATES = (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)

    def __init__(self, C, X, factors=(3,), length_scale="loo"):
        """length_scale is in units of the mean nearest-neighbour spacing of X.  With "loo"
        it is chosen by exact leave-one-out error (Rippa's formula), so a smooth set of
        centroids gets a wide kernel and a peaked one (output distributions) a narrow one."""
        self.C = np.asarray(C, dtype=np.float64)
        self.X = np.asarray(X, dtype=np.float64)
        self.d, self.N = self.C.shape[1], len(self.C)
        self.G = self.C @ self.C.T
        self.factors = tuple(factors)
        self.k = sum(f - 1 for f in self.factors)
        D2 = ((self.X[:, None] - self.X[None]) ** 2).sum(-1)
        nn = np.sqrt(np.partition(D2 + np.eye(self.N) * 1e9, 0, axis=1)[:, 0])
        self.spacing = float(nn.mean())
        best = None
        for ls in (self.CANDIDATES if length_scale == "loo" else (float(length_scale),)):
            A = np.zeros((self.N + 1, self.N + 1))
            A[: self.N, : self.N] = np.exp(-D2 / (2 * (ls * self.spacing) ** 2)) + 1e-10 * np.eye(self.N)
            A[: self.N, self.N] = A[self.N, : self.N] = 1.0
            Ainv = np.linalg.inv(A)
            coef = Ainv[: self.N, : self.N] @ self.C                # RBF coefficients
            loo = float(((coef / np.diag(Ainv)[: self.N, None]) ** 2).sum())
            if best is None or loo < best[0]:
                best = (loo, ls, Ainv)
        self.loo_error, self.length_scale = best[0], best[1]
        self.ell = self.length_scale * self.spacing
        self.M = best[2][:, : self.N]                               # (N+1, N): rhs @ M = weights

    # ---- reference-manifold operations -------------------------------------
    def wrap(self, U):
        U = np.atleast_2d(np.asarray(U, dtype=np.float64)).copy()
        o = 0
        for f in self.factors:
            U[:, o:o + f] /= np.linalg.norm(U[:, o:o + f], axis=1, keepdims=True)
            o += f
        return U

    def frame(self, U):
        """(m, p, k) orthonormal basis of the reference tangent space at each point."""
        U = np.atleast_2d(U)
        E = np.zeros((len(U), U.shape[1], self.k))
        o, a = 0, 0
        for f in self.factors:
            x = U[:, o:o + f]
            if f == 2:
                E[:, o, a], E[:, o + 1, a] = -x[:, 1], x[:, 0]
            else:
                ref = np.eye(3)[np.argmin(np.abs(x), axis=1)]
                e1 = np.cross(ref, x); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
                E[:, o:o + 3, a], E[:, o:o + 3, a + 1] = e1, np.cross(x, e1)
            o += f; a += f - 1
        return E

    def chart_path(self, U0, U1, T):
        """Great-circle interpolation in every sphere factor."""
        U0, U1 = self.wrap(U0), self.wrap(U1)
        t = np.linspace(0.0, 1.0, T)[:, None]
        out = np.zeros((T, U0.shape[1]))
        o = 0
        for f in self.factors:
            a, b = U0[0, o:o + f], U1[0, o:o + f]
            om = np.arccos(np.clip(a @ b, -1.0, 1.0))
            if om < 1e-9:
                out[:, o:o + f] = a
            else:
                if np.pi - om < 1e-6:                               # antipodal: any great circle will do
                    perp = self._any_perp(a)
                else:
                    perp = b - (a @ b) * a; perp /= np.linalg.norm(perp)
                out[:, o:o + f] = np.cos(t * om) * a + np.sin(t * om) * perp
            o += f
        return out

    @staticmethod
    def _any_perp(a):
        if len(a) == 2:
            return np.array([-a[1], a[0]])
        ref = np.eye(3)[np.argmin(np.abs(a))]
        e = np.cross(ref, a)
        return e / np.linalg.norm(e)

    def flow_step(self, U, coef, dt):
        U = np.atleast_2d(U)
        return self.wrap(U + dt * np.einsum("mpa,ma->mp", self.frame(U), coef))

    def dense_chart(self, n=None):
        parts = []
        for f in self.factors:
            if f == 2:
                a = np.linspace(0, 2 * np.pi, n or 72, endpoint=False)
                parts.append(np.stack([np.cos(a), np.sin(a)], 1))
            else:
                m = n or 3000                                       # Fibonacci lattice on S^2
                i = np.arange(m) + 0.5
                z = 1 - 2 * i / m; r = np.sqrt(1 - z * z); th = np.pi * (1 + 5 ** 0.5) * i
                parts.append(np.stack([r * np.cos(th), r * np.sin(th), z], 1))
        if len(parts) == 1:
            return parts[0]
        idx = np.stack(np.meshgrid(*[np.arange(len(p)) for p in parts], indexing="ij"), -1).reshape(-1, len(parts))
        return np.concatenate([p[idx[:, j]] for j, p in enumerate(parts)], axis=1)

    def knot_coords(self):
        return self.X.copy()

    # ---- interpolant -------------------------------------------------------
    def _kernel(self, U):
        diff = np.atleast_2d(U)[:, None, :] - self.X[None, :, :]    # (m, N, p)
        return np.exp(-(diff ** 2).sum(-1) / (2 * self.ell ** 2)), diff

    def weights(self, U, der=None):
        k, _ = self._kernel(U)
        return k @ self.M[: self.N] + self.M[self.N][None, :]

    def dweights(self, U):
        """(m, N, k) derivatives of the cardinal weights along the local tangent frame."""
        k, diff = self._kernel(U)
        dk = -diff / self.ell ** 2 * k[:, :, None]                  # (m, N, p) ambient derivative
        dk_t = np.einsum("mjp,mpa->mja", dk, self.frame(U))         # (m, N, k) along the frame
        return np.einsum("mja,jn->mna", dk_t, self.M[: self.N])

    def jacobian(self, U):
        return np.einsum("mna,nd->mda", self.dweights(U), self.C)


def make_manifold(geometry, shape, periodic, C_flat, coords=None):
    """The manifold class that fits a concept's geometry."""
    C_flat = np.asarray(C_flat, dtype=np.float64)
    if geometry == "sphere":
        return SphereProductManifold(C_flat, coords, factors=(3,))
    return SplineManifold(C_flat.reshape(tuple(shape) + (C_flat.shape[1],)), periodic)


def torus_reference(shape):
    """Reference coordinates (cos a, sin a, cos b, sin b) for a grid on S^1 x S^1 (or S^1)."""
    grids = np.stack(np.unravel_index(np.arange(int(np.prod(shape))), shape), 1)
    cols = []
    for a, n in enumerate(shape):
        ang = 2 * np.pi * grids[:, a] / n
        cols += [np.cos(ang), np.sin(ang)]
    return np.stack(cols, 1)


def transport_normal(man, U_path, r0):
    """Carry a normal offset r0 along a chart path, keeping it normal and norm-preserving.

    Discrete normal-bundle transport: at every step remove the component along the new
    tangent space and rescale.  r changes only inside span{centroid differences}.
    """
    r = np.asarray(r0, dtype=np.float64).copy()
    norm0 = np.linalg.norm(r)
    out = np.empty((len(U_path), len(r)))
    out[0] = r                                      # the path starts exactly at the natural activation
    for i in range(1, len(U_path)):
        tan, _ = man.tangent_projector_apply(U_path[i:i + 1], r[None, :])
        r = r - tan[0]
        nr = np.linalg.norm(r)
        if nr > 1e-12:
            r *= norm0 / nr
        out[i] = r
    return out


# ---------- behaviour space: sqrt-probabilities on the unit sphere ----------
def hellinger_embed(P):
    return np.sqrt(np.clip(P, 0.0, None))


class BehaviorManifold:
    """The same kind of manifold through sqrt-probability centroids, renormalised onto
    the unit sphere (so its points are valid distributions)."""

    def __init__(self, man):
        self.man = man
        if isinstance(man, SplineManifold):
            self.Ug = man.dense_chart(32 if man.k == 1 else 12)
        else:
            self.Ug = man.dense_chart()
        Y = man.point(self.Ug)
        self.Yg = Y / np.linalg.norm(Y, axis=1, keepdims=True)

    def point(self, U):
        Y = self.man.point(U)
        return Y / np.linalg.norm(Y, axis=1, keepdims=True)

    def jacobian(self, U):
        """Jacobian of the normalised map y = Y / |Y|."""
        Y = self.man.point(U); nrm = np.linalg.norm(Y, axis=1, keepdims=True)
        y = Y / nrm
        J = self.man.jacobian(U)
        J = J - y[:, :, None] * np.einsum("md,mda->ma", y, J)[:, None, :]
        return J / nrm[:, :, None]

    def deviation(self, P, refine=5):
        """Hellinger distance from each distribution to the behaviour manifold: nearest
        point on a dense sample, then Gauss-Newton refinement along the manifold (a step
        is kept only where it reduces the distance)."""
        S = hellinger_embed(np.atleast_2d(P))
        d2 = (S ** 2).sum(1)[:, None] + 1.0 - 2.0 * S @ self.Yg.T
        idx = d2.argmin(axis=1)
        U, best = self.Ug[idx].copy(), np.maximum(d2[np.arange(len(S)), idx], 0.0)
        for _ in range(refine):
            J = self.jacobian(U)
            res = S - self.point(U)
            JtJ = np.einsum("mda,mdb->mab", J, J) + 1e-9 * np.eye(self.man.k)
            step = np.linalg.solve(JtJ, np.einsum("mda,md->ma", J, res)[..., None])[..., 0]
            U_new = self.man.flow_step(U, step, 1.0)
            new = ((S - self.point(U_new)) ** 2).sum(1)
            ok = new < best
            U[ok], best[ok] = U_new[ok], new[ok]
        return np.sqrt(best / 2.0)


def chart_geodesic_matrix(man, normalise=False, T=48):
    """Path lengths between all pairs of class knots along chart paths, computed from
    the Gram matrix only (no d-dimensional points are formed).  With normalise=True the
    path is first projected onto the unit sphere (behaviour manifold, Hellinger length)."""
    K = man.knot_coords(); n = len(K)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            Tij = T
            if isinstance(man, SplineManifold):                     # ~8 samples per knot interval
                Tij = max(12, int(np.ceil(8 * np.abs(man.delta(K[i], K[j])).sum())) + 1)
            W = man.weights(man.chart_path(K[i], K[j], Tij))        # (T, N)
            WG = W @ man.G
            if normalise:
                nrm = np.sqrt(np.einsum("tn,tn->t", WG, W))
                cos = np.einsum("tn,tn->t", WG[:-1], W[1:]) / (nrm[:-1] * nrm[1:])
                seg = np.sqrt(np.maximum(2 - 2 * cos, 0.0)) / np.sqrt(2.0)
            else:
                dW = np.diff(W, axis=0)
                seg = np.sqrt(np.maximum(np.einsum("tn,tn->t", dW @ man.G, dW), 0.0))
            D[i, j] = D[j, i] = seg.sum()
    return D


def metric_agreement(man_h, beh, max_points=600, seed=0):
    """Local isometry test between the activation manifold and the behaviour manifold.

    Both induce a Riemannian metric on the concept's parameter space:
        g_h = J_h^T J_h   (Euclidean in activation space)
        g_y = J_y^T J_y   (Hellinger / Fisher in behaviour space)
    If the two geometries are shared up to scale, g_y = s^2 g_h with constant s.  We
    report how much the local length ratio s varies over the manifold and, in two
    dimensions, how anisotropic the comparison is (1 = conformal)."""
    U = man_h.dense_chart()
    if len(U) > max_points:
        U = U[np.random.default_rng(seed).choice(len(U), max_points, replace=False)]
    Jh, Jy = man_h.jacobian(U), beh.jacobian(U)
    gh = np.einsum("mda,mdb->mab", Jh, Jh); gy = np.einsum("mda,mdb->mab", Jy, Jy)
    lam = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(gh + 1e-12 * np.eye(man_h.k), gy))), axis=1)
    lam = np.maximum(lam, 1e-18)
    scale = np.exp(0.5 * np.log(lam).mean(1))                       # geometric-mean length ratio
    out = {"scale_cv": float(scale.std() / scale.mean())}
    if man_h.k > 1:
        an = np.sqrt(lam[:, -1] / lam[:, 0])
        out.update(anisotropy_median=float(np.median(an)), anisotropy_p90=float(np.percentile(an, 90)))
    return out


def relative_neighbourhood_graph(P):
    """Parameter-free proximity graph: i~j unless some third point is closer to both
    than they are to each other.  It always contains the minimum spanning tree."""
    P = np.asarray(P, dtype=np.float64)
    sq = (P ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0.0))
    lune = np.maximum(D[:, None, :], D[None, :, :]).min(axis=2)     # min over k of max(d_ik, d_jk)
    A = lune >= D * (1 - 1e-9)
    np.fill_diagonal(A, False)
    return A, D
