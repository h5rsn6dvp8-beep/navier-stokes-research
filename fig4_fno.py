# fig4_fno.py -- 1D spectral-truncation benchmark -> figure_4.png + Table 2 rows
#
# PDE (1D analogue of the compressive strain carrier of Prop. 2.3):
#       u_t - gamma * x * u_x = nu * u_xx ,   nu = 1/Re,  x in [-pi, pi) (periodic grid, packet is localised near 0)
# EXACT solution (no numerical solver involved): for every Fourier mode of the initial condition
#       u0(x) = sum_n c_n e^{i n x}   ->   u(x,t) = sum_n c_n exp(-nu n^2 E(t)) exp(i n e^{gamma t} x),
#       E(t) = (e^{2 gamma t} - 1)/(2 gamma)         (wavenumber drift k(t) = k0 e^{gamma t}, damping as in Eq. (4))
# Compared on the N = 128 grid:
#   * 2nd-order central finite differences + RK4  (baseline; convergence order is checked below)
#   * best possible M-mode Fourier representation (projection error)  -> what ANY M-mode surrogate cannot beat
#   * trained 1D FNO (needs PyTorch): one-step operator u(t) -> u(t+dt), rolled out autoregressively
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = argparse.ArgumentParser()
P.add_argument("--Re", type=float, default=5000.0)
P.add_argument("--gamma", type=float, default=1.2)          # = beta in the paper
P.add_argument("--k0", type=float, default=4.0)
P.add_argument("--s0", type=float, default=0.7)             # envelope width of the test packet
P.add_argument("--N", type=int, default=128)
P.add_argument("--M", type=int, default=10)                 # retained Fourier modes
P.add_argument("--T", type=float, default=1.8)
P.add_argument("--dt", type=float, default=0.05)            # FNO one-step size
P.add_argument("--t_train", type=float, default=0.65)       # training window
P.add_argument("--n_ic", type=int, default=128)             # training initial conditions
P.add_argument("--epochs", type=int, default=200)
P.add_argument("--width", type=int, default=24)
P.add_argument("--layers", type=int, default=4)
P.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 42, 89])
P.add_argument("--no_fno", action="store_true")
P.add_argument("--outdir", default=".")
A = P.parse_args()
NU, G = 1.0 / A.Re, A.gamma
L_BIG, NF, KMAX = 32.0, 4096, 48.0               # long window -> infinite-line solution (no periodic copies of the packet)

def grid(N): return -np.pi + 2 * np.pi * np.arange(N) / N

def coeffs(f):                                   # Fourier coefficients c_n of f (given on the long grid) at xi_n = pi n / L_BIG
    n = np.fft.fftfreq(NF, d=1.0 / NF); c = np.fft.fft(f) / NF * np.where(n % 2 == 0, 1.0, -1.0)
    xi = np.pi * n / L_BIG; keep = np.abs(xi) <= KMAX; return xi[keep], c[keep]

def packet(x, k0, s, xc=0.0, phi=0.0): return np.exp(-(x - xc)**2 / (2 * s**2)) * np.cos(k0 * (x - xc) + phi)

def exact(nc, t, x):
    xi, c = nc; E = (np.exp(2 * G * t) - 1) / (2 * G)
    return np.real(np.exp(1j * np.outer(x, xi) * np.exp(G * t)) @ (c * np.exp(-NU * xi**2 * E)))

def relerr(u, ref): return np.linalg.norm(u - ref) / np.linalg.norm(ref)

def fd_run(N, times, nc, dt=0.0025):
    x = grid(N); h = 2 * np.pi / N; u = exact(nc, 0.0, x)
    rhs = lambda v: G * x * (np.roll(v, -1) - np.roll(v, 1)) / (2 * h) + NU * (np.roll(v, -1) - 2 * v + np.roll(v, 1)) / h**2
    out, t = {}, 0.0
    for T in times:
        for _ in range(int(round((T - t) / dt))):
            k1 = rhs(u); k2 = rhs(u + .5 * dt * k1); k3 = rhs(u + .5 * dt * k2); k4 = rhs(u + dt * k3)
            u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = T; out[T] = u.copy()
    return x, out

def project(u, M):                               # best M-mode (|n| <= M) Fourier approximation on the periodic grid
    uh = np.fft.fft(u); n = np.fft.fftfreq(len(u), d=1.0 / len(u)); uh[np.abs(n) > M] = 0
    return np.real(np.fft.ifft(uh))

fine = -L_BIG + 2 * L_BIG * np.arange(NF) / NF; nc_test = coeffs(packet(fine, A.k0, A.s0))
times = np.round(np.arange(0, A.T + 1e-9, A.dt), 10); x = grid(A.N)
U_ex = np.array([exact(nc_test, t, x) for t in times])
kt = A.k0 * np.exp(G * times); tstar = np.log(A.M / A.k0) / G
print(f"cutoff crossing: k(t*)=M={A.M} at t*={tstar:.3f}  (log({A.M}/{A.k0})/{G})")

# ---- finite-difference baseline + convergence check ----
_, fd = fd_run(A.N, list(times[1:]), nc_test)
E_fd = np.array([0.0] + [relerr(fd[t], U_ex[i + 1]) for i, t in enumerate(times[1:])])
print("\nFD convergence check at t=0.30 (expected order ~2):")
errs = {}
for N in (64, 128, 256, 512):
    xx, f = fd_run(N, [0.30], nc_test); errs[N] = relerr(f[0.30], exact(nc_test, 0.30, xx)); print(f"  N={N:4d}  rel err = {errs[N]:.3e}")
for a, b in ((64, 128), (128, 256), (256, 512)): print(f"  observed order {a}->{b}: {np.log2(errs[a] / errs[b]):.2f}")
E_proj = np.array([relerr(project(u, A.M), u) for u in U_ex])

# ---- FNO (PyTorch) ----
E_fno = None
if not A.no_fno:
    try:
        import torch, torch.nn as nn
    except ImportError:
        print("\n[PyTorch not installed -> FNO part skipped. Run `pip install torch` and rerun.]"); torch = None
    if torch is not None:
        class SpectralConv1d(nn.Module):
            def __init__(s, cin, cout, modes):
                super().__init__(); s.cout, s.modes = cout, modes
                s.w = nn.Parameter(torch.randn(cin, cout, modes, dtype=torch.cfloat) / (cin * cout))
            def forward(s, v):
                B, _, N = v.shape; vh = torch.fft.rfft(v)
                out = torch.zeros(B, s.cout, N // 2 + 1, dtype=torch.cfloat, device=v.device)
                out[:, :, :s.modes] = torch.einsum("bix,iox->box", vh[:, :, :s.modes], s.w)
                return torch.fft.irfft(out, n=N)
        class FNO1d(nn.Module):
            def __init__(s, modes, width, layers):
                super().__init__(); s.lift = nn.Linear(2, width)
                s.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(layers)])
                s.byp = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
                s.proj = nn.Linear(width, 1); s.xg = None
            def forward(s, u):                                    # u: (B, N)
                B, N = u.shape
                xg = torch.linspace(-1, 1, N, device=u.device).expand(B, N)
                h = s.lift(torch.stack([u, xg], -1)).permute(0, 2, 1)
                for i, (sp, by) in enumerate(zip(s.spec, s.byp)):
                    h = sp(h) + by(h)
                    if i < len(s.spec) - 1: h = torch.nn.functional.gelu(h)
                return u + s.proj(h.permute(0, 2, 1)).squeeze(-1)  # residual one-step map
        def make_data(rng):
            X, Y = [], []
            for _ in range(A.n_ic):
                f = packet(fine, rng.uniform(3.0, 4.5), rng.uniform(0.55, 0.7), rng.uniform(-.25, .25), rng.uniform(0, 2 * np.pi)); nc = coeffs(f)
                for t in np.arange(0, A.t_train - A.dt + 1e-9, A.dt):   # ONLY states inside the training window
                    X.append(exact(nc, t, x)); Y.append(exact(nc, t + A.dt, x))
            return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)
        E_all = []
        for sd in A.seeds:
            torch.manual_seed(sd); rng = np.random.default_rng(sd)
            X, Y = make_data(rng); model = FNO1d(A.M, A.width, A.layers)
            opt = torch.optim.Adam(model.parameters(), lr=2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs)
            for ep in range(A.epochs):
                perm = torch.randperm(len(X))
                for b in range(0, len(X), 64):
                    idx = perm[b:b + 64]; pred = model(X[idx])
                    loss = (torch.linalg.norm(pred - Y[idx], dim=1) / torch.linalg.norm(Y[idx], dim=1)).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
            with torch.no_grad():
                u = torch.tensor(U_ex[0], dtype=torch.float32)[None]; err = [0.0]
                for i in range(1, len(times)):
                    u = model(u); err.append(relerr(u[0].numpy().astype(float), U_ex[i]))
            E_all.append(err); print(f"  seed {sd}: final train loss {loss.item():.2e}, rollout err @t_train={E_all[-1][int(round(A.t_train/A.dt))]:.3e}, @T={E_all[-1][-1]:.3e}", flush=True)
        E_fno = np.array(E_all)

# ---- Table 2 rows ----
print("\nTable 2 (LaTeX rows). Times on the rollout grid; k(t)=k0 exp(gamma t):")
for tq, label in ((0.30, "Training Window"), (0.65, "Training Cutoff Boundary"), (0.80, "Spectral Blind Zone Entry"), (1.55, "Total Information Saturation")):
    i = int(np.argmin(np.abs(times - tq)))
    fno = f"$({E_fno[:, i].mean() / 10**np.floor(np.log10(E_fno[:, i].mean())):.2f} \\pm {E_fno[:, i].std() / 10**np.floor(np.log10(E_fno[:, i].mean())):.2f}) \\times 10^{{{int(np.floor(np.log10(E_fno[:, i].mean())))}}}$" if E_fno is not None else "n/a"
    print(f"${times[i]:.2f}$ & ${kt[i]:.2f}$ & {label} & {fno} & ${E_fd[i]:.2e}$ & ${E_proj[i]:.2e}$ \\\\")

# ---- Figure 4 ----
os.makedirs(A.outdir, exist_ok=True); plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].axvspan(0, A.t_train, color="0.9", label=rf"FNO training window $t\leq{A.t_train:g}$")
ax[0].semilogy(times[1:], E_fd[1:], color="0.4", ls="--", label=f"2nd-order FD, $N={A.N}$")
ax[0].semilogy(times, np.maximum(E_proj, 1e-6), color="tab:purple", ls=":", lw=2, label=rf"best {A.M}-mode Fourier approximation (band-limited output)")
if E_fno is not None:
    m, sd = E_fno.mean(0), E_fno.std(0)
    ax[0].semilogy(times[1:], m[1:], color="tab:blue", lw=2, label=rf"trained FNO ($M={A.M}$), {len(A.seeds)}-seed mean")
    ax[0].fill_between(times[1:], np.maximum(m - sd, 1e-6)[1:], (m + sd)[1:], color="tab:blue", alpha=.2)
ax[0].axhline(1.0, color="r", ls=":", lw=1, label=r"total saturation ($\|e\|=\|u\|$)"); ax[0].axvline(tstar, color="k", ls="--", lw=1)
ax[0].set_xlabel("$t$"); ax[0].set_ylabel(r"relative $L^2$ error"); ax[0].set_ylim(1e-3, 3); ax[0].set_title("(a) error vs. time"); ax[0].legend(fontsize=7.5, loc="lower right"); ax[0].grid(alpha=.3)
tt = np.linspace(0, A.T, 200); ax[1].plot(tt, A.k0 * np.exp(G * tt), color="tab:green", label=rf"$k(t)=k_0e^{{\gamma t}}$, $k_0={A.k0:g}$, $\gamma={G:g}$")
ax[1].axhline(A.M, color="tab:purple", ls="--", label=rf"FNO cutoff $M={A.M}$"); ax[1].axhspan(A.M, ax[1].get_ylim()[1] if False else A.k0 * np.exp(G * A.T), color="tab:purple", alpha=.08)
ax[1].plot([tstar], [A.M], "ko"); ax[1].annotate(rf"$t^*={tstar:.2f}$", (tstar, A.M), (tstar + .15, A.M - 4)); ax[1].set_xlabel("$t$"); ax[1].set_ylabel("wavenumber $k$")
ax[1].set_title("(b) wavenumber drift"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(A.outdir, "figure_4.png"), dpi=250, bbox_inches="tight"); print("\nSaved figure_4.png")
np.savez(os.path.join(A.outdir, "fig4_data.npz"), times=times, E_fd=E_fd, E_proj=E_proj, E_fno=E_fno if E_fno is not None else np.array([]))