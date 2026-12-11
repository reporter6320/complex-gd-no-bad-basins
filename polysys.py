"""Square polynomial systems, gradient descent driver (C backend), Hessians and
critical-point search for L(z) = 1/2 ||F(z) - c||^2."""
import ctypes
import itertools
import math
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "libgd.so")
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, "gd.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC",
                           os.path.join(HERE, "gd.c"), "-o", SO, "-lm"])
_lib = ctypes.CDLL(SO)
_P = np.ctypeslib.ndpointer
for name, dt in (("gd_complex", np.float64), ("gd_real", np.float64)):
    fn = getattr(_lib, name)
    fn.restype = None
    fn.argtypes = [ctypes.c_int, ctypes.c_int, _P(np.int32), _P(np.int32), _P(dt), _P(dt), ctypes.c_int,
                   _P(dt), ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                   _P(np.int32), _P(np.int32), _P(np.float64), _P(np.float64)]

STATUS = {0: "root", 1: "stuck", 2: "diverged", 3: "undecided"}


def monomials(n, d):
    return [e for e in itertools.product(range(d + 1), repeat=n) if sum(e) <= d]


class PolySystem:
    """F_i(z) = sum_m coef[m] z^exps[m], components given as lists of (exp, coef)."""

    def __init__(self, comps, field="C"):
        self.N = len(comps)          # number of equations
        self.field = field
        self.comps = comps
        exps, coefs, off = [], [], [0]
        for comp in comps:
            for e, a in comp:
                exps.append(e)
                coefs.append(a)
            off.append(len(exps))
        self.n = len(comps[0][0][0])  # number of variables
        self.exps = np.array(exps, dtype=np.int32).reshape(-1, self.n)
        self.coef = np.array(coefs, dtype=complex if field == "C" else float)
        self.off = np.array(off, dtype=np.int32)

    @staticmethod
    def random(degrees, field="C", rng=None, kostlan=True, nvars=None):
        """Kostlan-random dense system: coefficient of z^e in a degree-d component has
        variance multinomial(d; e, d-|e|)."""
        rng = rng or np.random.default_rng()
        n = nvars or len(degrees)
        comps = []
        for d in degrees:
            comp = []
            for e in monomials(n, d):
                var = (math.factorial(d) / (math.prod(math.factorial(k) for k in e)
                       * math.factorial(d - sum(e)))) if kostlan else 1.0
                if field == "C":
                    a = (rng.normal() + 1j * rng.normal()) * math.sqrt(var / 2)
                else:
                    a = rng.normal() * math.sqrt(var)
                comp.append((e, a))
            comps.append(comp)
        return PolySystem(comps, field)

    # ---- evaluation (numpy, single point) ----
    def eval(self, z, second=False):
        n, N = self.n, self.N
        z = np.asarray(z, dtype=complex if self.field == "C" else float)
        f = np.zeros(N, dtype=z.dtype)
        J = np.zeros((N, n), dtype=z.dtype)
        T = np.zeros((N, n, n), dtype=z.dtype) if second else None
        for i in range(N):
            for m in range(self.off[i], self.off[i + 1]):
                e = self.exps[m]
                a = self.coef[m]
                f[i] += a * np.prod(z ** e)
                for k in range(n):
                    if e[k] == 0:
                        continue
                    e1 = e.copy(); e1[k] -= 1
                    J[i, k] += a * e[k] * np.prod(z ** e1)
                    if second:
                        for l in range(n):
                            if e1[l] == 0:
                                continue
                            e2 = e1.copy(); e2[l] -= 1
                            T[i, k, l] += a * e[k] * e1[l] * np.prod(z ** e2)
        return f, J, T

    # ---- gradient descent (C) ----
    def gd(self, c, starts, maxit=200000, ftol=1e-9, gtol=1e-11, zmax=1e6):
        starts = np.asarray(starts)
        ns = starts.shape[0]
        st = np.zeros(ns, np.int32); its = np.zeros(ns, np.int32)
        fn = np.zeros(ns); gn = np.zeros(ns)
        if self.field == "C":
            z = np.ascontiguousarray(starts.astype(complex)).view(np.float64).ravel().copy()
            coef = np.ascontiguousarray(self.coef).view(np.float64).ravel().copy()
            cc = np.ascontiguousarray(np.asarray(c, complex)).view(np.float64).ravel().copy()
            _lib.gd_complex(self.n, self.N, self.off, self.exps.ravel().copy(), coef, cc, ns, z, maxit,
                            ftol, gtol, zmax, st, its, fn, gn)
            zf = z.view(complex).reshape(ns, self.n)
        else:
            z = np.ascontiguousarray(starts.astype(float)).ravel().copy()
            _lib.gd_real(self.n, self.N, self.off, self.exps.ravel().copy(), self.coef.copy(),
                         np.asarray(c, float).copy(), ns, z, maxit, ftol, gtol, zmax, st, its, fn, gn)
            zf = z.reshape(ns, self.n)
        return dict(z=zf, status=st, iters=its, fnorm=fn, gnorm=gn)

    # ---- real-coordinate gradient and Hessian of L ----
    def grad_hess(self, z, c):
        f, J, T = self.eval(z, second=True)
        f = f - c
        if self.field == "R":
            g = J.T @ f
            H = J.T @ J + np.einsum("i,ikl->kl", f, T)
            return f, J, T, g, H
        g = J.conj().T @ f
        A = J.conj().T @ J
        B = np.einsum("i,ikl->kl", f.conj(), T)
        H = np.block([[A.real + B.real, -A.imag - B.imag],
                      [A.imag - B.imag, A.real - B.real]])
        return f, J, T, np.concatenate([g.real, g.imag]), H

    def critical_points(self, c, starts, maxit=200, tol=1e-11):
        """Newton's method on grad L = 0 (finds roots and saddles alike)."""
        n = self.n
        found = []
        for z0 in starts:
            z = np.array(z0, dtype=complex if self.field == "C" else float)
            for _ in range(maxit):
                f, J, T, g, H = self.grad_hess(z, c)
                if np.linalg.norm(g) < tol:
                    found.append(z.copy())
                    break
                d = np.linalg.lstsq(H, -g, rcond=1e-12)[0]
                if self.field == "C":
                    d = d[:n] + 1j * d[n:]
                z = z + d
                if np.linalg.norm(z) > 1e6 or not np.all(np.isfinite(z)):
                    break
        # deduplicate
        uniq = []
        for z in found:
            if self.n > self.N or all(np.linalg.norm(z - u) > 1e-6 * (1 + np.linalg.norm(u)) for u in uniq):
                uniq.append(z)
        return uniq

    def classify_critical(self, z, c, ftol=1e-7):
        f, J, T, g, H = self.grad_hess(z, c)
        ev = np.linalg.eigvalsh(H)
        sv = np.linalg.svd(J, compute_uv=False)
        out = dict(z=z, fnorm=np.linalg.norm(f), eig=ev, sv=sv, is_root=np.linalg.norm(f) < ftol)
        if self.field == "C" and not out["is_root"]:
            # Lemma check: Hessian on the real 2-plane {w, iw}, w = unit kernel vector of J
            U, S, Vh = np.linalg.svd(J)
            w = Vh.conj().T[:, -1]
            q = f.conj() @ np.einsum("ikl,k,l->i", T, w, w)
            P = np.stack([np.concatenate([w.real, w.imag]),
                          np.concatenate([(1j * w).real, (1j * w).imag])], axis=1)
            Hw = P.T @ H @ P
            out["q_abs"] = abs(q)
            out["Hw_eig"] = np.linalg.eigvalsh(Hw)
        return out
