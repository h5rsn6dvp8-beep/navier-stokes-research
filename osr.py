import numpy as np, scipy.linalg as sla
def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N); c = np.hstack([2, np.ones(N - 1), 2]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T; dX = X - X.T; D = np.outer(c, 1 / c) / (dX + np.eye(N + 1)); D -= np.diag(D.sum(1)); return D, x
def orr_sommerfeld(Re, alpha, N=80):
    D, y = cheb(N); D2 = D @ D; D4 = D2 @ D2; I = np.eye(N + 1)
    U = 1 - y**2; Upp = -2 * np.ones_like(y); L = D2 - alpha**2 * I
    A = D4 - 2 * alpha**2 * D2 + alpha**4 * I - 1j * alpha * Re * (np.diag(U) @ L - np.diag(Upp))
    B = -1j * alpha * Re * L
    for r, row in ((0, I[0]), (N, I[N]), (1, D[0]), (N - 1, D[N])): A[r, :] = row; B[r, :] = 0
    w, v = sla.eig(A, B); ok = np.isfinite(w) & (np.abs(w) < 5); w, v = w[ok], v[:, ok]
    return w, v, y, D
if __name__ == "__main__":
    for N in (60, 80, 100):
        w, v, y, D = orr_sommerfeld(10000, 1.0, N); i = np.argmax(w.imag); print("N",N,"Re=1e4 alpha=1 :", w[i], " (Orszag 1971: 0.23752649+0.00373967j)")
    from scipy.optimize import brentq
    f = lambda Re: orr_sommerfeld(Re, 1.02056, 80)[0].imag.max()
    print("critical Re (alpha=1.02056):", brentq(f, 5000, 6500, xtol=1e-3), " (literature 5772.22)")
    for Re in (20000, 40000):
        for N in (100, 140):
            w, v, y, D = orr_sommerfeld(Re, 1.0, N); i = np.argmax(w.imag); print("Re",Re,"N",N,":", w[i])