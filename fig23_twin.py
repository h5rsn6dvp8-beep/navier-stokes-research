# fig23_twin.py -- Twin-simulation experiment -> figure_2.png, figure_3.png
#   (a) wave packet injected at x_c into the cavity at t_inj; control and perturbed twins marched together
#   (b) packet orientation is set from the MEASURED local strain axes at x_c (not assumed 0 / pi/2)
#   (c) theory curves (Prop. 2.3) use the MEASURED mean strain rate gamma at x_c
#   (d) two amplitudes: eps0 = 0.20 (paper) and eps0 = 0.01 (near-linear), both normalised by E(0)
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solver import FlowState, clone_state, compute_vorticity

P = argparse.ArgumentParser()
P.add_argument("--N", type=int, default=64)
P.add_argument("--Re", type=float, default=2500.0)
P.add_argument("--k0", type=float, default=28.0)
P.add_argument("--sigma", type=float, default=0.08)
P.add_argument("--tinj", type=float, default=2.0)
P.add_argument("--twin", type=float, default=0.8)          # twin integration time after injection
P.add_argument("--eps", type=float, nargs="+", default=[0.20, 0.01])
P.add_argument("--kcut", type=float, default=15.0)         # |k| > kcut = "high wavenumber"
P.add_argument("--check_N", type=int, default=0)           # e.g. 128: repeat and report max deviation
P.add_argument("--outdir", default=".")
A = P.parse_args()
XC = (0.5, 0.5)

def centres(s):
    return 0.5 * (s.u[:-1, :] + s.u[1:, :]), 0.5 * (s.v[:, :-1] + s.v[:, 1:])

def grads(s):
    uc, vc = centres(s); h = s.h
    return (uc, vc, np.gradient(uc, h, axis=0), np.gradient(uc, h, axis=1),
            np.gradient(vc, h, axis=0), np.gradient(vc, h, axis=1))

def strain_at(s, xc=XC):
    """gamma, compressive-axis angle, vorticity at xc from the 2x2 block of cell centres around it."""
    N = s.N; i0, j0 = int(round(xc[0] * N)), int(round(xc[1] * N))
    uc, vc, ux, uy, vx, vy = grads(s); sl = (slice(i0 - 1, i0 + 1), slice(j0 - 1, j0 + 1))
    a = 0.5 * (ux[sl] - vy[sl]).mean(); b = 0.5 * (uy[sl] + vx[sl]).mean(); w = (vx[sl] - uy[sl]).mean()
    gam = np.hypot(a, b)
    vals, vecs = np.linalg.eigh(np.array([[a, b], [b, -a]]))   # vals ascending: vals[0] = -gamma
    comp = vecs[:, 0]                                          # eigenvector of the compressive (-gamma) direction
    return gam, np.arctan2(comp[1], comp[0]), w

def packet_psi(N, theta, eps0):
    x = np.arange(N + 1) / N; X, Y = np.meshgrid(x, x, indexing="ij"); dx, dy = X - XC[0], Y - XC[1]
    return (eps0 / A.k0) * np.exp(-(dx**2 + dy**2) / (2 * A.sigma**2)) * np.sin(A.k0 * (np.cos(theta) * dx + np.sin(theta) * dy))

def inject(s, theta, eps0):
    psi = packet_psi(s.N, theta, eps0); h = s.h
    s.u += (psi[:, 1:] - psi[:, :-1]) / h          # u =  d(psi)/dy   (exactly discretely divergence-free)
    s.v += -(psi[1:, :] - psi[:-1, :]) / h         # v = -d(psi)/dx
    s.u[0, :] = s.u[-1, :] = 0.0; s.v[:, 0] = s.v[:, -1] = 0.0
    s._Cu_old = s._Cv_old = None                   # same (Euler) restart for control and perturbed twins

def band_enstrophy(w, h, kcut):
    N = w.shape[0]; k = 2 * np.pi * np.fft.fftfreq(N, d=h); K = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    wh = np.fft.fft2(w) / N**2
    return np.sum(np.abs(wh[K > kcut])**2)         # Parseval: part of integral of omega^2 over the unit square

def ism_map(s, eps_reg=1e-8):
    uc, vc, ux, uy, vx, vy = grads(s); h = s.h
    ax, ay = uc * ux + vc * uy, uc * vx + vc * vy
    px, py = np.gradient(s.p, h, axis=0), np.gradient(s.p, h, axis=1)
    cross = np.abs(ax * py - ay * px)
    gam = np.hypot(0.5 * (ux - vy), 0.5 * (uy + vx))
    return gam * (1 + 2 * cross / (np.hypot(ax, ay) * np.hypot(px, py) + eps_reg))

def run(N):
    t0 = time.time(); dt = 0.25 / N; h = 1.0 / N
    base = FlowState(N, A.Re)
    for _ in range(int(round(A.tinj / dt))): base.step(dt)
    gam0, theta_c, w0 = strain_at(base)
    print(f"[N={N}] t_inj={base.time:.3f}: gamma(x_c)={gam0:.3f}, compressive-axis angle={np.degrees(theta_c):.1f} deg, "
          f"omega(x_c)={w0:.3f} (rotation rate omega/2={abs(w0)/2:.3f}; gamma/(omega/2)={gam0/(abs(w0)/2+1e-12):.2f})")
    cases = {}                                                  # (eps, 'comp'|'ext') -> state
    for e in A.eps:
        for name, th in (("comp", theta_c), ("ext", theta_c + np.pi / 2)):
            s = clone_state(base); inject(s, th, e); cases[(e, name)] = s
    ctrl = clone_state(base); ctrl._Cu_old = ctrl._Cv_old = None
    _s0 = cases[(A.eps[-1], "comp")]; _d = compute_vorticity(_s0) - compute_vorticity(ctrl)
    _k = 2*np.pi*np.fft.fftfreq(N, d=h); _K2 = sum(np.meshgrid(_k, _k, indexing="ij")[i]**2 for i in (0, 1)); _w = np.abs(np.fft.fft2(_d))**2
    k2eff = np.sum(_w*_K2)/np.sum(_w)
    nsteps = int(round(A.twin / dt)); rec = {k: [] for k in cases}; hk_dw = {k: [] for k in cases}
    hk_pert = {k: [] for k in cases}; hk_ctrl = []; gam_t = []; tt = []
    def record():
        wc = compute_vorticity(ctrl); hk_ctrl.append(band_enstrophy(wc, h, A.kcut)); gam_t.append(strain_at(ctrl)[0]); tt.append(ctrl.time)
        for k, s in cases.items():
            wp = compute_vorticity(s); d = wp - wc
            rec[k].append(np.sum(d**2) * h**2); hk_dw[k].append(band_enstrophy(d, h, A.kcut)); hk_pert[k].append(band_enstrophy(wp, h, A.kcut))
    record()
    for _ in range(nsteps):
        ctrl.step(dt)
        for s in cases.values(): s.step(dt)
        record()
    print(f"[N={N}] twin run finished in {time.time()-t0:.1f}s, max|div|={max(s.divergence_max() for s in cases.values()):.1e}")
    return dict(t=np.array(tt), E={k: np.array(v) for k, v in rec.items()}, hk_dw={k: np.array(v) for k, v in hk_dw.items()},
                hk_pert={k: np.array(v) for k, v in hk_pert.items()}, hk_ctrl=np.array(hk_ctrl), gam=np.array(gam_t),
                gam0=gam0, theta_c=theta_c, k2eff=k2eff, w0=w0, cases=cases, ctrl=ctrl)

def theory(tau, gam, k0, Re):
    comp = np.exp(-2 * k0**2 / (2 * gam * Re) * (np.exp(2 * gam * tau) - 1))   # enstrophy ~ amplitude^2
    ext = np.exp(-2 * k0**2 / (2 * gam * Re) * (1 - np.exp(-2 * gam * tau)))
    return comp, ext

R = run(A.N)
tau = R["t"] - R["t"][0]; gbar = R["gam"].mean()
print(f"measured strain rate at x_c: gamma(t_inj)={R['gam0']:.3f}, time-mean over window gamma_bar={gbar:.3f}")
th_c, th_e = theory(tau, gbar, A.k0, A.Re)
k2eff = R["k2eff"]; diff_only = np.exp(-2*k2eff*tau/A.Re)
print(f"\nPacket enstrophy-weighted <k^2>={k2eff:.0f} (k0^2={A.k0**2:.0f}); viscous-only (no strain) E(tau_end)/E(0)={diff_only[-1]:.3f}")
print("\nNormalised differential enstrophy E(tau_end)/E(0):")
print(f"  theory (Prop 2.3, gamma_bar):  comp={th_c[-1]:.3f}  ext={th_e[-1]:.3f}  ratio comp/ext={th_c[-1]/th_e[-1]:.3f}")
for e in A.eps:
    c = R["E"][(e, "comp")]; x = R["E"][(e, "ext")]
    print(f"  numerics eps0={e:<5}:           comp={c[-1]/c[0]:.3f}  ext={x[-1]/x[0]:.3f}  ratio comp/ext={(c[-1]/c[0])/(x[-1]/x[0]):.3f}")
e0 = A.eps[0]
sup = R["hk_pert"][(e0, "comp")] / R["hk_dw"][(e0, "comp")]
print(f"\nHigh-k (|k|>{A.kcut:g}) enstrophy, perturbed / subtracted (eps0={e0}): tau=0: {sup[0]:.2f}, tau_end: {sup[-1]:.2f}")
print(f"High-k enstrophy, control (background) / subtracted signal at tau_end: {R['hk_ctrl'][-1]/R['hk_dw'][(e0,'comp')][-1]:.2f}")

if A.check_N:
    R2 = run(A.check_N); dev = 0.0
    for k in R["E"]:
        a = R["E"][k] / R["E"][k][0]; b = np.interp(R["t"], R2["t"], R2["E"][k]) / R2["E"][k][0]
        dev = max(dev, np.max(np.abs(np.log(a / b))))
    print(f"\nResolution check N={A.N} vs N={A.check_N}: max |ln(E_N/E_N')| over all cases = {dev:.3f}")

import os; os.makedirs(A.outdir, exist_ok=True)
plt.rcParams.update({"font.size": 10})
col = {"comp": "tab:blue", "ext": "tab:orange"}; lab = {"comp": "compressive axis", "ext": "extensional axis"}
# ---------------- Figure 2 ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for nm in ("comp", "ext"):
    ax[0].semilogy(R["t"], R["hk_pert"][(e0, nm)], color=col[nm], ls="-" if nm == "comp" else "--", label=f"perturbed twin, {lab[nm]} (unsubtracted)")
ax[0].semilogy(R["t"], R["hk_ctrl"], color="grey", label="control twin (background)")
ax[0].semilogy(R["t"], R["hk_dw"][(e0, "comp")], color="k", ls=":", label=r"subtracted $\Delta\omega$ (compressive)")
ax[0].set_xlabel("$t$"); ax[0].set_ylabel(rf"enstrophy in $|k|>{A.kcut:g}$"); ax[0].set_title("(a) high-wavenumber enstrophy"); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=.3)
wf = compute_vorticity(R["cases"][(e0, "comp")])
im = ax[1].imshow(wf.T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=-8, vmax=8)
ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$y$"); ax[1].set_title(rf"(b) vorticity $\omega$, perturbed twin, $t={R['t'][-1]:.1f}$")
fig.colorbar(im, ax=ax[1], shrink=.85); fig.tight_layout(); fig.savefig(os.path.join(A.outdir, "figure_2.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
# ---------------- Figure 3 ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for e, ls in zip(A.eps, ("-", "-.")):
    for nm in ("comp", "ext"):
        E = R["E"][(e, nm)]; ax[0].semilogy(tau, E / E[0], color=col[nm], ls=ls, label=rf"simulation, {lab[nm]}, $\varepsilon_0={e:g}$")
ax[0].semilogy(tau, th_c, "k-", lw=1, label=rf"theory (Prop. 2.3), $\bar\gamma={gbar:.2f}$, compressive")
ax[0].semilogy(tau, th_e, "k--", lw=1, label="theory, extensional")
ax[0].semilogy(tau, diff_only, color="grey", ls=":", lw=1.2, label=r"viscous decay only, broadband $\langle k^2\rangle$")
ax[0].set_xlabel(r"$t-t_{\rm inj}$"); ax[0].set_ylabel(r"$\|\Delta\omega\|^2 / \|\Delta\omega(t_{\rm inj})\|^2$"); ax[0].set_title("(a) differential enstrophy vs. theory")
ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
I = np.log1p(ism_map(R["cases"][(e0, "comp")])); thr = 0.68 * I.max()
im = ax[1].imshow(I.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma"); fig.colorbar(im, ax=ax[1], shrink=.85, label=r"$\ln(1+\mathcal{I}_{\rm SM})$")
ii, jj = np.where(I > thr); ax[1].scatter((ii + .5) / R["cases"][(e0, 'comp')].N, (jj + .5) / R["cases"][(e0, 'comp')].N, s=4, c="cyan", label=r"$>0.68\,\max$")
ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$y$"); ax[1].set_title(rf"(b) $\mathcal{{I}}_{{\rm SM}}$, $t={R['t'][-1]:.1f}$"); ax[1].legend(loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(A.outdir, "figure_3.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
print("\nSaved figure_2.png and figure_3.png")