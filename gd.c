// Gradient descent with Armijo backtracking on L(z) = 1/2 ||F(z) - c||^2
// for square polynomial systems F: K^n -> K^n, K = C (complex) or R (real).
// Polynomial system stored as: for each component i, monomials m in [off[i], off[i+1]),
// with exponent vector exps[m*n .. m*n+n-1] and coefficient coef[m] (complex: re/im pairs).
#include <complex.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define MAXN 12
#define MAXD 16

typedef double complex cplx;

static void eval_c(int n, int N, const int *off, const int *exps, const cplx *coef,
                   const cplx *c, const cplx *z, cplx *f, cplx *J) {
    cplx pw[MAXN][MAXD + 1];
    for (int j = 0; j < n; j++) {
        pw[j][0] = 1.0;
        for (int e = 1; e <= MAXD; e++) pw[j][e] = pw[j][e - 1] * z[j];
    }
    for (int i = 0; i < N; i++) {
        f[i] = -c[i];
        for (int k = 0; k < n; k++) J[i * n + k] = 0;
        for (int m = off[i]; m < off[i + 1]; m++) {
            const int *e = exps + m * n;
            cplx v = coef[m];
            for (int j = 0; j < n; j++) v *= pw[j][e[j]];
            f[i] += v;
            for (int k = 0; k < n; k++) {
                if (e[k] == 0) continue;
                cplx d = coef[m] * (double)e[k];
                for (int j = 0; j < n; j++) d *= (j == k) ? pw[j][e[j] - 1] : pw[j][e[j]];
                J[i * n + k] += d;
            }
        }
    }
}

static void eval_r(int n, int N, const int *off, const int *exps, const double *coef,
                   const double *c, const double *z, double *f, double *J) {
    double pw[MAXN][MAXD + 1];
    for (int j = 0; j < n; j++) {
        pw[j][0] = 1.0;
        for (int e = 1; e <= MAXD; e++) pw[j][e] = pw[j][e - 1] * z[j];
    }
    for (int i = 0; i < N; i++) {
        f[i] = -c[i];
        for (int k = 0; k < n; k++) J[i * n + k] = 0;
        for (int m = off[i]; m < off[i + 1]; m++) {
            const int *e = exps + m * n;
            double v = coef[m];
            for (int j = 0; j < n; j++) v *= pw[j][e[j]];
            f[i] += v;
            for (int k = 0; k < n; k++) {
                if (e[k] == 0) continue;
                double d = coef[m] * (double)e[k];
                for (int j = 0; j < n; j++) d *= (j == k) ? pw[j][e[j] - 1] : pw[j][e[j]];
                J[i * n + k] += d;
            }
        }
    }
}

// status: 0 = root (||f|| < ftol), 1 = stationary non-root (||grad|| < gtol, ||f|| >= ftol),
//         2 = diverged (||z|| > zmax), 3 = undecided (maxit reached)
void gd_complex(int n, int N, const int *off, const int *exps, const double *coef_ri,
                const double *c_ri, int nstarts, double *z_ri, int maxit,
                double ftol, double gtol, double zmax,
                int *status, int *iters, double *fnorm, double *gnorm) {
    int nm = off[N];
    cplx *coef = malloc(sizeof(cplx) * nm);
    for (int m = 0; m < nm; m++) coef[m] = coef_ri[2 * m] + I * coef_ri[2 * m + 1];
    cplx c[MAXN];
    for (int i = 0; i < N; i++) c[i] = c_ri[2 * i] + I * c_ri[2 * i + 1];

    for (int s = 0; s < nstarts; s++) {
        cplx z[MAXN], f[MAXN], J[MAXN * MAXN], g[MAXN], zt[MAXN], ft[MAXN], Jt[MAXN * MAXN];
        for (int j = 0; j < n; j++) z[j] = z_ri[2 * (s * n + j)] + I * z_ri[2 * (s * n + j) + 1];
        double eta = 1e-2;
        int st = 3, it;
        double L = 0, gg = 0;
        eval_c(n, N, off, exps, coef, c, z, f, J);
        for (it = 0; it < maxit; it++) {
            L = 0;
            for (int i = 0; i < N; i++) L += creal(f[i] * conj(f[i]));
            L *= 0.5;
            gg = 0;
            for (int k = 0; k < n; k++) {
                g[k] = 0;
                for (int i = 0; i < N; i++) g[k] += conj(J[i * n + k]) * f[i];
                gg += creal(g[k] * conj(g[k]));
            }
            if (sqrt(2 * L) < ftol) { st = 0; break; }
            if (sqrt(gg) < gtol) { st = 1; break; }
            double zn = 0;
            for (int j = 0; j < n; j++) zn += creal(z[j] * conj(z[j]));
            if (sqrt(zn) > zmax) { st = 2; break; }
            eta *= 2.0;
            int ok = 0;
            for (int bt = 0; bt < 60; bt++) {
                for (int j = 0; j < n; j++) zt[j] = z[j] - eta * g[j];
                eval_c(n, N, off, exps, coef, c, zt, ft, Jt);
                double Lt = 0;
                for (int i = 0; i < N; i++) Lt += creal(ft[i] * conj(ft[i]));
                Lt *= 0.5;
                if (isfinite(Lt) && Lt <= L - 0.5 * eta * gg) { ok = 1; break; }
                eta *= 0.5;
            }
            if (!ok) { st = 1; break; }  // cannot decrease: numerically stationary
            memcpy(z, zt, sizeof(cplx) * n);
            memcpy(f, ft, sizeof(cplx) * N);
            memcpy(J, Jt, sizeof(cplx) * N * n);
        }
        for (int j = 0; j < n; j++) {
            z_ri[2 * (s * n + j)] = creal(z[j]);
            z_ri[2 * (s * n + j) + 1] = cimag(z[j]);
        }
        status[s] = st; iters[s] = it; fnorm[s] = sqrt(2 * L); gnorm[s] = sqrt(gg);
    }
    free(coef);
}

void gd_real(int n, int N, const int *off, const int *exps, const double *coef,
             const double *c, int nstarts, double *z_all, int maxit,
             double ftol, double gtol, double zmax,
             int *status, int *iters, double *fnorm, double *gnorm) {
    for (int s = 0; s < nstarts; s++) {
        double z[MAXN], f[MAXN], J[MAXN * MAXN], g[MAXN], zt[MAXN], ft[MAXN], Jt[MAXN * MAXN];
        memcpy(z, z_all + s * n, sizeof(double) * n);
        double eta = 1e-2;
        int st = 3, it;
        double L = 0, gg = 0;
        eval_r(n, N, off, exps, coef, c, z, f, J);
        for (it = 0; it < maxit; it++) {
            L = 0;
            for (int i = 0; i < N; i++) L += f[i] * f[i];
            L *= 0.5;
            gg = 0;
            for (int k = 0; k < n; k++) {
                g[k] = 0;
                for (int i = 0; i < N; i++) g[k] += J[i * n + k] * f[i];
                gg += g[k] * g[k];
            }
            if (sqrt(2 * L) < ftol) { st = 0; break; }
            if (sqrt(gg) < gtol) { st = 1; break; }
            double zn = 0;
            for (int j = 0; j < n; j++) zn += z[j] * z[j];
            if (sqrt(zn) > zmax) { st = 2; break; }
            eta *= 2.0;
            int ok = 0;
            for (int bt = 0; bt < 60; bt++) {
                for (int j = 0; j < n; j++) zt[j] = z[j] - eta * g[j];
                eval_r(n, N, off, exps, coef, c, zt, ft, Jt);
                double Lt = 0;
                for (int i = 0; i < N; i++) Lt += ft[i] * ft[i];
                Lt *= 0.5;
                if (isfinite(Lt) && Lt <= L - 0.5 * eta * gg) { ok = 1; break; }
                eta *= 0.5;
            }
            if (!ok) { st = 1; break; }
            memcpy(z, zt, sizeof(double) * n);
            memcpy(f, ft, sizeof(double) * N);
            memcpy(J, Jt, sizeof(double) * N * n);
        }
        memcpy(z_all + s * n, z, sizeof(double) * n);
        status[s] = st; iters[s] = it; fnorm[s] = sqrt(2 * L); gnorm[s] = sqrt(gg);
    }
}
