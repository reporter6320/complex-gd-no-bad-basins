"""Batched full-batch gradient descent (Armijo backtracking) for small complex- or real-valued
networks with holomorphic activations. The gradient of L = 1/2 sum |pred - y|^2 is J^H f
(backprop with conjugated local derivatives); for real parameters the conjugates are no-ops."""
import numpy as np

ACT = {
    "quad": (lambda t: t * t, lambda t: 2 * t),
    "cubic": (lambda t: t ** 3, lambda t: 3 * t * t),
    "tanh": (np.tanh, lambda t: 1 - np.tanh(t) ** 2),
    "exp": (np.exp, np.exp),
}


class Net:
    """depth 1: pred = sum_j v_j s(w_j . x);  depth 2: pred = v . s(W2 s(W1 x))."""

    def __init__(self, d, widths, act):
        self.d, self.widths, self.act = d, list(widths), act
        dims = [d] + self.widths
        self.shapes = [(dims[i + 1], dims[i]) for i in range(len(self.widths))] + [(self.widths[-1],)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.P = sum(self.sizes)

    def unpack(self, th):  # th: (B, P)
        out, o = [], 0
        for s, n in zip(self.shapes, self.sizes):
            out.append(th[:, o:o + n].reshape((th.shape[0],) + s)); o += n
        return out

    def forward(self, th, X):
        s, _ = ACT[self.act]
        *Ws, v = self.unpack(th)
        h = np.broadcast_to(X, (th.shape[0],) + X.shape)  # (B, N, d)
        cache = []
        for W in Ws:
            a = np.einsum("bkd,bnd->bnk", W, h)
            cache.append((h, a))
            h = s(a)
        pred = np.einsum("bnk,bk->bn", h, v)
        return pred, (cache, h)

    def loss_grad(self, th, X, y):
        _, ds = ACT[self.act]
        *Ws, v = self.unpack(th)
        pred, (cache, hL) = self.forward(th, X)
        f = pred - y
        L = 0.5 * np.sum(np.abs(f) ** 2, axis=1)
        gv = np.einsum("bnk,bn->bk", hL.conj(), f)
        g_h = f[:, :, None] * v.conj()[:, None, :]  # (B, N, k_last)
        grads = []
        for W, (h, a) in zip(reversed(Ws), reversed(cache)):
            g_a = ds(a).conj() * g_h
            grads.append(np.einsum("bnk,bnd->bkd", g_a, h.conj()))
            g_h = np.einsum("bkd,bnk->bnd", W.conj(), g_a)
        grads = grads[::-1]
        g = np.concatenate([gr.reshape(th.shape[0], -1) for gr in grads] + [gv], axis=1)
        return L, g

    def loss(self, th, X, y):
        pred, _ = self.forward(th, X)
        return 0.5 * np.sum(np.abs(pred - y) ** 2, axis=1)


def train(net, X, y, th0, maxit=20000, rtol=1e-10, gtol=1e-12):
    """Returns final params, losses, grad norms and status:
    0 = global (L < rtol * L0), 1 = stalled at a non-global stationary point, 2 = diverged, 3 = undecided."""
    th = th0.copy()
    B = th.shape[0]
    eta = np.full(B, 1e-2)
    L0, g = net.loss_grad(th, X, y)
    L = L0.copy()
    active = np.ones(B, bool)
    status = np.full(B, 3)
    with np.errstate(all="ignore"):
        for it in range(maxit):
            idx = np.where(active)[0]
            if len(idx) == 0:
                break
            Li, gi = net.loss_grad(th[idx], X, y)
            L[idx] = Li
            gg = np.sum(np.abs(gi) ** 2, axis=1)
            bad = ~np.isfinite(Li) | ~np.isfinite(gg) | (np.abs(th[idx]).max(axis=1) > 1e6)
            done_glob = Li < rtol * L0[idx]
            done_stat = (np.sqrt(gg) < gtol * np.maximum(1, np.sqrt(L0[idx]))) & ~done_glob
            for mask, code in ((bad, 2), (done_glob & ~bad, 0), (done_stat & ~bad, 1)):
                status[idx[mask]] = code
                active[idx[mask]] = False
            keep = ~(bad | done_glob | done_stat)
            idx, Li, gi, gg = idx[keep], Li[keep], gi[keep], gg[keep]
            if len(idx) == 0:
                continue
            e = eta[idx] * 2.0
            accepted = np.zeros(len(idx), bool)
            new = th[idx].copy()
            for _ in range(50):
                todo = ~accepted
                if not todo.any():
                    break
                cand = th[idx[todo]] - e[todo, None] * gi[todo]
                Lc = net.loss(cand, X, y)
                ok = np.isfinite(Lc) & (Lc <= Li[todo] - 0.5 * e[todo] * gg[todo])
                sub = np.where(todo)[0]
                new[sub[ok]] = cand[ok]
                accepted[sub[ok]] = True
                e[sub[~ok]] *= 0.5
            stuck = ~accepted
            status[idx[stuck]] = 1
            active[idx[stuck]] = False
            th[idx] = new
            eta[idx] = e
    Lf, gf = net.loss_grad(th, X, y)
    return th, Lf, np.sqrt(np.sum(np.abs(gf) ** 2, axis=1)), L0, status
