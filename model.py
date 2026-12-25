"""White-noise Toeplitz matrices M on CP^n and (CP^1)^n, written from the definitions.

M = int |c_x><c_x| rho^{1/2} W(dx),  E <v,Mv>^2 = int F_v^2 dnu,  dnu = K * (probability measure).
Basis: normalised monomials.  CP^n: c_x[alpha] = sqrt(mult alpha) x^alpha, x a unit vector of C^{n+1}.

Sampling is exact in law (no quadrature):
  CP^1   each diagonal of M is an independent Gaussian vector; its covariance is diagonalised by the
         Casimir of the conjugation action, eigenvalues lambda_l = k!(k+1)!/((k-l)!(k+l+1)!).
  CP^2   the block of fixed weight alpha-beta has covariance K int c c c c dmu, a Dirichlet integral.
  (CP^1)^n   M = F x ... x F applied to a GUE matrix, F the CP^1 filter.
"""
import numpy as np
from math import comb
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.special import gammaln
from scipy.sparse.linalg import eigsh
from scipy.sparse import diags

TOL = 1e-10      # covariance eigenvalues below this are dropped


def lam_cpn(k, n, l):
    l = np.asarray(l, float)
    return np.exp(gammaln(k + 1) + gammaln(k + n + 1) - gammaln(k - l + 1) - gammaln(k + l + n + 1))


def cp1_blocks(k):
    """For d = 0..L: (d, A_d) with M[a, a+d] = (A_d g)[a], A_d = eigenvectors * sqrt(lambda_l)."""
    K = k + 1
    l = np.arange(k + 1)
    L = int(l[lam_cpn(k, 1, l) > TOL].max())
    j = k / 2
    out = []
    for d in range(L + 1):
        a = np.arange(K - d)                      # row index, m1 = j - a, m2 = j - a - d
        m1, m2 = j - a, j - a - d
        diag = 2 * j * (j + 1) - 2 * m1 * m2
        cp = lambda m: np.sqrt(np.maximum(j * (j + 1) - m * (m + 1), 0))
        off = -cp(m1[1:]) * cp(m2[1:])            # couples a-1 and a
        if len(a) == 1:
            ev, Q = diag.copy(), np.ones((1, 1))
        else:
            ev, Q = eigh_tridiagonal(diag, off, select='i', select_range=(0, L - d))
        ls = np.arange(d, L + 1)[:Q.shape[1]]
        assert np.allclose(ev, ls * (ls + 1), atol=1e-6 * (k + 1) ** 2), (k, d, ev[:3])
        out.append((d, Q * np.sqrt(lam_cpn(k, 1, ls))))
    return out


class CP1:
    n = 1

    def __init__(self, k):
        self.k, self.K = k, k + 1
        self.blocks = cp1_blocks(k)
        if k > 600:
            self.blocks = [(d, A.astype(np.float32)) for d, A in self.blocks]
        self.L = len(self.blocks) - 1
        self.s2 = self.K / (2 * k + 1)

    def diagonals(self, rng):
        out = []
        for d, A in self.blocks:
            m = A.shape[1]
            if d == 0:
                out.append(A @ rng.standard_normal(m).astype(A.dtype))
            else:
                g = (rng.standard_normal((m, 2)) / np.sqrt(2)).astype(A.dtype)
                r = A @ g
                out.append(r[:, 0] + 1j * r[:, 1])
        return out

    def sample(self, rng):
        ds = self.diagonals(rng)
        offs = list(range(len(ds))) + [-d for d in range(1, len(ds))]
        data = ds + [np.conj(v) for v in ds[1:]]
        M = diags(data, offs, shape=(self.K, self.K), dtype=np.complex128, format='csr')
        return M.toarray() if self.K <= 300 else M


class CPn2:
    """CP^2."""
    n = 2

    def __init__(self, k):
        self.k = k
        al = np.array([(a1, a2) for a1 in range(k + 1) for a2 in range(k + 1 - a1)])
        self.al = al
        self.K = K = len(al)
        index = -np.ones((k + 1, k + 1), int)
        index[al[:, 0], al[:, 1]] = np.arange(K)
        full = np.column_stack([k - al.sum(1), al])          # (a0,a1,a2)
        lmult = gammaln(k + 1) - gammaln(full + 1).sum(1)
        allowed = lam_cpn(k, 2, np.arange(k + 1))
        self.blocks = []
        for m1 in range(0, k + 1):
            for m2 in range(-k, k + 1):
                if m1 == 0 and m2 < 0:
                    continue
                b1, b2 = al[:, 0] - m1, al[:, 1] - m2
                ok = (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= k)
                I = np.nonzero(ok)[0]
                if len(I) == 0:
                    continue
                J = index[b1[I], b2[I]]
                # C[p,q] = E M[I_p,J_p] conj M[I_q,J_q]
                half = 0.5 * (lmult[I] + lmult[J])
                g = [0.5 * (full[I, t] + full[J, t]) for t in range(3)]
                lg = sum(gammaln((g[t][:, None] + g[t][None, :]) + 1) for t in range(3))
                C = np.exp(np.log(K) + np.log(2.0) - gammaln(2 * k + 3) + lg + half[:, None] + half[None, :])
                if len(I) > 60:
                    ev, Q = eigh(C, subset_by_value=(TOL, 10.0), driver='evr')
                else:
                    ev, Q = eigh(C)
                    Q, ev = Q[:, ev > TOL], ev[ev > TOL]
                if m1 == 0 and m2 == 0:
                    top = np.sort(ev)[-1]
                    assert abs(top - 1) < 1e-7, top
                    d = np.sort(ev)[::-1]
                    want = np.concatenate([[allowed[l]] * (l + 1) for l in range(k + 1)])
                    want = want[want > TOL * 10]
                    assert np.allclose(d[:len(want)], want, rtol=1e-4, atol=1e-9), 'spectrum check'
                A = Q * np.sqrt(ev)
                self.blocks.append((I, J, A.astype(np.float32) if k > 24 else A, m1 == 0 and m2 == 0))
        self.s2 = K / comb(2 * k + 2, 2)

    def sample(self, rng):
        M = np.zeros((self.K, self.K), complex)
        for I, J, A, zero in self.blocks:
            m = A.shape[1]
            if zero:
                M[I, J] = A @ rng.standard_normal(m).astype(A.dtype)
            else:
                r = A @ (rng.standard_normal((m, 2)) / np.sqrt(2)).astype(A.dtype)
                v = r[:, 0] + 1j * r[:, 1]
                M[I, J] = v
                M[J, I] = np.conj(v)
        return M


class Prod:
    """(CP^1)^n with O(k,...,k)."""

    def __init__(self, k, n):
        self.k, self.n = k, n
        K1 = k + 1
        self.K1, self.K = K1, K1 ** n
        F = np.zeros((K1 * K1, K1 * K1))
        for d, A in cp1_blocks(k):
            C = A @ A.T                                    # covariance of the d-th diagonal
            ev, Q = np.linalg.eigh(C)
            S = (Q * np.sqrt(np.maximum(ev, 0))) @ Q.T     # its square root
            for sign in ([1] if d == 0 else [1, -1]):
                a = np.arange(K1 - d)
                idx = (a * K1 + a + d) if sign > 0 else ((a + d) * K1 + a)
                F[np.ix_(idx, idx)] = S
        self.F = F
        self.s2 = (K1 / (2 * k + 1)) ** n

    def sample(self, rng):
        K, K1, n = self.K, self.K1, self.n
        X = rng.standard_normal((K, K)) + 1j * rng.standard_normal((K, K))
        G = (X + X.conj().T) / 2                           # E|G_ij|^2 = 1
        T = G.reshape([K1] * (2 * n))
        perm = [p for i in range(n) for p in (i, n + i)]
        T = T.transpose(perm).reshape([K1 * K1] * n)
        for axis in range(n):
            shp = T.shape
            A = T.reshape(int(np.prod(shp[:axis])), shp[axis], int(np.prod(shp[axis + 1:])))
            if A.shape[0] == 1:
                Ar = A.reshape(shp[axis], -1)
                Ar = self.F @ np.ascontiguousarray(Ar.real) + 1j * (self.F @ np.ascontiguousarray(Ar.imag))
            elif A.shape[2] == 1:
                Ar = A.reshape(-1, shp[axis])
                Ar = np.ascontiguousarray(Ar.real) @ self.F.T + 1j * (np.ascontiguousarray(Ar.imag) @ self.F.T)
            else:
                Ar = np.stack([self.F @ np.ascontiguousarray(a.real) + 1j * (self.F @ np.ascontiguousarray(a.imag)) for a in A])
            T = Ar.reshape(shp)
        T = T.reshape([K1] * (2 * n))
        inv = np.argsort(perm)
        return T.transpose(inv).reshape(K, K)


def top_eigs(M, m=8):
    K = M.shape[0]
    if K <= 300:
        w, V = eigh(M if isinstance(M, np.ndarray) else M.toarray(), subset_by_index=(max(K - m, 0), K - 1))
    else:
        return lanczos(M, m)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


def lanczos(M, m, tol=1e-6, maxit=600):
    """Top m eigenpairs of a Hermitian matrix, full reorthogonalisation (ARPACK is slow for complex M)."""
    K = M.shape[0]
    maxit = min(maxit, K)
    rng = np.random.default_rng(12345)
    q = rng.standard_normal(K) + 1j * rng.standard_normal(K)
    Q = np.empty((maxit, K), complex)
    al, be = [], []
    Q[0] = q / np.linalg.norm(q)
    for j in range(maxit):
        z = M @ Q[j]
        al.append(np.vdot(Q[j], z).real)
        for _ in range(2):
            z -= Q[:j + 1].T @ np.conj(Q[:j + 1] @ np.conj(z))
        b = np.linalg.norm(z)
        if (j >= 3 * m and j % 20 == 0) or j == maxit - 1:
            w, S = eigh_tridiagonal(np.array(al), np.array(be), select='i', select_range=(j + 1 - m, j))
            if np.max(b * np.abs(S[-1])) < tol * 30 and b * np.abs(S[-1, -1]) < tol:
                break
        if j + 1 < maxit:
            be.append(b)
            Q[j + 1] = z / b
    V = Q[:len(al)].T @ S
    return w[::-1], V[:, ::-1]


# ---------- coherent states ----------

class Coh:
    """Coherent vectors and ascent on the manifold.  Points: array (S, n, 2) for products, (S, n+1) for CP^n."""

    def __init__(self, kind, k, n):
        self.kind, self.k, self.n = kind, k, n
        if kind == 'cp':
            if n == 1:
                al = np.array([(k - a, a) for a in range(k + 1)])
            else:
                al = np.array([(k - a1 - a2, a1, a2) for a1 in range(k + 1) for a2 in range(k + 1 - a1)])
            self.al = [al]
        else:
            one = np.array([(k - a, a) for a in range(k + 1)])
            self.al = [one] * n
        self.sm = [np.exp(0.5 * (gammaln(k + 1) - gammaln(al + 1).sum(1))) for al in self.al]

    def rand(self, S, rng):
        nf, dim = len(self.al), self.al[0].shape[1]
        x = rng.standard_normal((S, nf, dim)) + 1j * rng.standard_normal((S, nf, dim))
        return x / np.linalg.norm(x, axis=2, keepdims=True)

    def factor(self, x, f, grad=False):
        al, k = self.al[f], self.k
        S, dim = x.shape
        P = np.ones((S, dim, k + 1), complex)
        for e in range(1, k + 1):
            P[:, :, e] = P[:, :, e - 1] * x
        mono = [P[:, i, al[:, i]] for i in range(dim)]
        c = self.sm[f] * np.prod(mono, axis=0)
        if not grad:
            return c
        dc = []
        for i in range(dim):
            t = self.sm[f] * al[:, i] * P[:, i, np.maximum(al[:, i] - 1, 0)]
            for j in range(dim):
                if j != i:
                    t = t * mono[j]
            dc.append(t)
        return c, np.stack(dc, 1)                       # (S, dim, K1)

    def vec(self, x):
        c = self.factor(x[:, 0], 0)
        for f in range(1, len(self.al)):
            c = (c[:, :, None] * self.factor(x[:, f], f)[:, None, :]).reshape(len(x), -1)
        return c

    def val_grad(self, x, A):
        """value q(x) = |<c_x,v>|^2 (A = vector) or c^* M c (A = matrix); gradient d/d conj x."""
        nf = len(self.al)
        parts = [self.factor(x[:, f], f, grad=True) for f in range(nf)]
        def tens(cs):
            c = cs[0]
            for d in cs[1:]:
                c = (c[:, :, None] * d[:, None, :]).reshape(len(x), -1)
            return c
        c = tens([p[0] for p in parts])                  # (S,K)
        if A.ndim == 1:
            ov = c.conj() @ A
            val = np.abs(ov) ** 2
            left = None
        else:
            Mc = (A @ c.T).T
            val = np.einsum('sa,sa->s', c.conj(), Mc).real
        grads = []
        for f in range(nf):
            g = []
            for i in range(x.shape[2]):
                dc = tens([p[1][:, i] if j == f else p[0] for j, p in enumerate(parts)])
                if A.ndim == 1:
                    g.append((dc.conj() @ A) * np.conj(ov))
                else:
                    g.append(np.einsum('sa,sa->s', dc.conj(), Mc))
            grads.append(np.stack(g, 1))
        return val, np.stack(grads, 1)                   # (S,nf,dim)

    def ascend(self, x, A, iters=60, tol=1e-10):
        """Gradient ascent with step 1/(k*value), tangent to the sphere."""
        val, g = self.val_grad(x, A)
        step = np.ones(len(x))
        for _ in range(iters):
            g = g - x * np.sum(x.conj() * g, axis=2, keepdims=True)
            eta = step / (self.k * np.maximum(np.abs(val), 0.3 if A.ndim > 1 else 0.05))
            y = x + eta[:, None, None] * g
            y /= np.linalg.norm(y, axis=2, keepdims=True)
            v2, g2 = self.val_grad(y, A)
            up = v2 > val
            gain = np.max(np.where(up, v2 - val, 0))
            x = np.where(up[:, None, None], y, x)
            g = np.where(up[:, None, None], g2, g + 0)
            val = np.where(up, v2, val)
            step = np.where(up, np.minimum(step * 1.3, 2.0), step * 0.4)
            if up.all() and gain < tol:
                break
        return x, val


# ---------- theory ----------

def r_d(k, d):
    return comb(k, d) / comb(2 * k, d)


def kappa_fin(kind, k, n):
    """kappa at level k from the second order perturbation: prod over modes of degree >= 2 of (1-r)/(1-2r)."""
    logk = 0.0
    if kind == 'cp':
        for d in range(2, k + 1):
            r = r_d(k, d)
            logk += comb(n + d - 1, d) * (np.log1p(-r) - np.log1p(-2 * r))
    else:
        r1 = np.array([r_d(k, d) for d in range(min(k, 80) + 1)])
        r, deg = r1, np.arange(len(r1))
        for _ in range(n - 1):
            r = np.outer(r, r1).ravel()
            deg = np.add.outer(deg, np.arange(len(r1))).ravel()
        r = r[deg >= 2]
        logk = np.sum(np.log1p(-r) - np.log1p(-2 * r))
    return float(np.exp(logk))


def kappa_lim(n):
    return float(np.exp(sum(comb(n + d - 1, d) * (np.log1p(-2.0 ** -d) - np.log1p(-2.0 ** (1 - d)))
                            for d in range(2, 90))))
