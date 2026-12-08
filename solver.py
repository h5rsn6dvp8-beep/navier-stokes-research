# solver.py  -- Staggered MAC + Chorin projection, lid-driven cavity [0,1]^2
# u: (N+1, N) at (i*h, (j+.5)h) ; v: (N, N+1) at ((i+.5)h, j*h) ; p: (N, N) cell centres
# Convection: 2nd-order central (conservative form). Time: AB2 (convection) + explicit Euler (diffusion).
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

class FlowState:
    def __init__(self, N, Re):
        self.N, self.Re, self.h = N, Re, 1.0 / N
        self.u = np.zeros((N + 1, N)); self.v = np.zeros((N, N + 1)); self.p = np.zeros((N, N))
        self.time = 0.0
        self._Cu_old = None; self._Cv_old = None
        self._solve = self._build_poisson(N, self.h)

    @staticmethod
    def _build_poisson(N, h):
        # Neumann Laplacian on cell centres, index = i*N + j. Diagonal = -(number of neighbours).
        idx = np.arange(N * N).reshape(N, N)
        rows, cols, vals = [], [], []
        def link(a, b):
            rows.extend([a.ravel(), a.ravel()]); cols.extend([b.ravel(), a.ravel()])
            vals.extend([np.ones(a.size), -np.ones(a.size)])
            rows.extend([b.ravel(), b.ravel()]); cols.extend([a.ravel(), b.ravel()])
            vals.extend([np.ones(a.size), -np.ones(a.size)])
        link(idx[:-1, :], idx[1:, :]); link(idx[:, :-1], idx[:, 1:])
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(N * N, N * N)).tocsr() / h**2
        A = A.tolil(); A[0, :] = 0.0; A[0, 0] = 1.0       # gauge: p[0,0] = 0
        return spla.factorized(A.tocsc())                  # SuperLU/UMFPACK pre-factorisation

    def _rhs(self):
        N, h, Re = self.N, self.h, self.Re
        u, v = self.u, self.v
        up = np.zeros((N + 1, N + 2)); up[:, 1:-1] = u
        up[:, 0] = -u[:, 0]; up[:, -1] = 2.0 - u[:, -1]            # no-slip floor, lid u=1
        vp = np.zeros((N + 2, N + 1)); vp[1:-1, :] = v
        vp[0, :] = -v[0, :]; vp[-1, :] = -v[-1, :]                 # no-slip side walls
        # corner (x=ih, y=jh) products, shape (N+1, N+1)
        ua = 0.5 * (up[:, :-1] + up[:, 1:])
        vc = 0.5 * (vp[:-1, :] + vp[1:, :])
        uv = ua * vc
        uc = 0.5 * (u[:-1, :] + u[1:, :]); vcc = 0.5 * (v[:, :-1] + v[:, 1:])
        Cu = np.zeros_like(u); Cv = np.zeros_like(v)
        Cu[1:-1, :] = (uc[1:, :]**2 - uc[:-1, :]**2) / h + (uv[1:-1, 1:] - uv[1:-1, :-1]) / h
        Cv[:, 1:-1] = (vcc[:, 1:]**2 - vcc[:, :-1]**2) / h + (uv[1:, 1:-1] - uv[:-1, 1:-1]) / h
        Du = np.zeros_like(u); Dv = np.zeros_like(v)
        Du[1:-1, :] = (u[2:, :] + u[:-2, :] + up[1:-1, 2:] + up[1:-1, :-2] - 4 * u[1:-1, :]) / h**2
        Dv[:, 1:-1] = (v[:, 2:] + v[:, :-2] + vp[2:, 1:-1] + vp[:-2, 1:-1] - 4 * v[:, 1:-1]) / h**2
        return Cu, Cv, Du / Re, Dv / Re

    def step(self, dt):
        N, h = self.N, self.h
        Cu, Cv, Du, Dv = self._rhs()
        if self._Cu_old is None: Cu_ab, Cv_ab = Cu, Cv
        else: Cu_ab, Cv_ab = 1.5 * Cu - 0.5 * self._Cu_old, 1.5 * Cv - 0.5 * self._Cv_old
        self._Cu_old, self._Cv_old = Cu, Cv
        us = self.u + dt * (-Cu_ab + Du); vs = self.v + dt * (-Cv_ab + Dv)
        div = (us[1:, :] - us[:-1, :] + vs[:, 1:] - vs[:, :-1]) / h
        b = (div / dt).ravel(); b[0] = 0.0
        self.p = self._solve(b).reshape(N, N)
        self.u = us; self.v = vs
        self.u[1:-1, :] -= dt * (self.p[1:, :] - self.p[:-1, :]) / h
        self.v[:, 1:-1] -= dt * (self.p[:, 1:] - self.p[:, :-1]) / h
        self.time += dt

    def run(self, t_end, dt):
        for _ in range(int(np.ceil(t_end / dt))): self.step(dt)

    def divergence_max(self):
        return np.abs((self.u[1:, :] - self.u[:-1, :] + self.v[:, 1:] - self.v[:, :-1]) / self.h).max()

def clone_state(s):
    n = FlowState.__new__(FlowState); n.__dict__.update({k: (x.copy() if isinstance(x, np.ndarray) else x) for k, x in s.__dict__.items()}); return n

def compute_vorticity(s):
    """omega = dv/dx - du/dy at interior cell corners (N-1, N-1) -> averaged to cell centres (N, N)."""
    N, h = s.N, s.h
    w = (s.v[1:, 1:-1] - s.v[:-1, 1:-1]) / h - (s.u[1:-1, 1:] - s.u[1:-1, :-1]) / h   # (N-1,N-1) at corners
    wp = np.zeros((N + 1, N + 1)); wp[1:-1, 1:-1] = w
    return 0.25 * (wp[:-1, :-1] + wp[1:, :-1] + wp[:-1, 1:] + wp[1:, 1:])
print("Solver modülü başarıyla yüklendi!")