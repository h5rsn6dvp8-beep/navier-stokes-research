# fig5_scaling.py -> figure_5.png
#  (a) predictability horizon T_pred(Re,h,p) from Eq. (8)  [phenomenological formula, constants stated below]
#  (b) Reynolds shear stress of the least-stable Tollmien-Schlichting mode of plane Poiseuille flow,
#      from a REAL Orr-Sommerfeld eigenvalue computation (Chebyshev collocation; validated: Re_c = 5772.22, Orszag 1971 c)
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from osr import orr_sommerfeld

P = argparse.ArgumentParser()
P.add_argument("--c_L", type=float, default=1.0); P.add_argument("--C_p", type=float, default=1e-2)
P.add_argument("--delta_tol", type=float, default=0.1); P.add_argument("--eps_mach", type=float, default=1e-16)
P.add_argument("--outdir", default="."); A = P.parse_args()

def T_pred(Re, N, p):                       # Eq. (8) with L = U = ||u||_L2 = 1 ; eta = Re^(-3/4), h = 1/N
    h_eta = (1.0 / N) * Re**0.75
    arg = A.delta_tol / (A.eps_mach + A.C_p * h_eta**p * Re**0.25)
    return np.where(arg > 1, np.log(np.maximum(arg, 1.0)) / (A.c_L * np.sqrt(Re)), 0.0)

# ---- Orr-Sommerfeld: critical Reynolds number and Reynolds-stress profiles ----
ALPHA_C = 1.02056
Rec = brentq(lambda Re: orr_sommerfeld(Re, ALPHA_C, 80)[0].imag.max(), 5000, 6500, xtol=1e-3)
print(f"critical Reynolds number (plane Poiseuille, alpha={ALPHA_C}): {Rec:.2f}  (literature: 5772.22)")
modes = {}
for Re, N, alpha in ((Rec, 100, ALPHA_C), (1e4, 100, 1.0), (2e4, 140, 1.0), (4e4, 140, 1.0)):
    w, v, y, D = orr_sommerfeld(Re, alpha, N); i = np.argmax(w.imag); c = w[i]; phi = v[:, i]; dphi = D @ phi
    tau = 0.5 * alpha * np.imag(dphi * np.conj(phi)); tau /= np.abs(tau).max()      # -<u'v'> = (alpha/2) Im(phi' conj(phi))
    yc = np.sqrt(1 - c.real); Uprime = 2 * yc; dc = (alpha * Re * Uprime) ** (-1 / 3)
    modes[Re] = dict(y=y, tau=tau, c=c, yc=yc, dc=dc, alpha=alpha)
    # layer width from the profile: y-extent over which |dtau/dy| > 0.5 max near y_c (upper half-channel)
    m = (y > 0.5) & (y < 0.99); dt = np.abs(np.gradient(tau, y)); sel = m & (dt > 0.5 * dt[m].max())
    modes[Re]["width"] = np.ptp(y[sel]) if sel.sum() > 1 else np.nan
    print(f"Re={Re:9.1f} alpha={alpha}: c={c.real:.5f}{c.imag:+.5f}i  y_c={yc:.4f}  delta_c=(alpha Re U')^(-1/3)={dc:.4f}  profile width={modes[Re]['width']:.4f}")
ks = sorted(modes); print("profile width ratios (vs Re^(-1/3) prediction):")
for a, b in zip(ks[:-1], ks[1:]): print(f"  Re {a:.0f}->{b:.0f}: measured {modes[b]['width']/modes[a]['width']:.3f}, delta_c ratio {modes[b]['dc']/modes[a]['dc']:.3f}")

os.makedirs(A.outdir, exist_ok=True); plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
Re = np.logspace(2, 6, 600)
C0 = A.C_p
for N, ls in ((64, "--"), (256, "-")):
    for p, col in ((2, "tab:blue"), (6, "tab:red")):
        A.C_p = C0; T = T_pred(Re, N, p); T = np.where(T > 0, T, np.nan); ax[0].loglog(Re, T, color=col, ls=ls, label=f"$N={N}$, $p={p}$")
        A.C_p = C0 * 1e-1; lo = np.where(T_pred(Re, N, p) > 0, T_pred(Re, N, p), np.nan); A.C_p = C0 * 1e1; hi = np.where(T_pred(Re, N, p) > 0, T_pred(Re, N, p), np.nan)
        ax[0].fill_between(Re, np.nan_to_num(hi, nan=1e-12), np.nan_to_num(lo, nan=1e-12), color=col, alpha=.10, lw=0)
A.C_p = C0
ax[0].loglog(Re, 1 / np.sqrt(Re), color="0.5", ls=":", label=r"$\mathrm{Re}^{-1/2}$")
ax[0].set_xlabel("Reynolds number Re"); ax[0].set_ylabel(r"$T_{\rm pred}$ (units of $L/U$)"); ax[0].set_ylim(1e-4, 3); ax[0].set_title(rf"(a) Eq. (7), nominal constants ($\tilde C_p={C0:g}$, band $\times10^{{\pm1}}$)"); ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=8)
for (Re_, md), col in zip(sorted(modes.items()), ("tab:green", "tab:blue", "tab:orange", "tab:red")):
    m = md["y"] >= 0.0; ax[1].plot(md["tau"][m], md["y"][m], color=col, label=rf"Re$={Re_:.0f}$, $c={md['c'].real:.3f}$")
    ax[1].axhline(md["yc"], color=col, ls=":", lw=.8)
ax[1].set_xlabel(r"normalised Reynolds shear stress $-\langle u'v'\rangle$"); ax[1].set_ylabel("$y$ (channel half-width = 1)"); ax[1].set_ylim(0.55, 1.0); ax[1].set_title("(b) TS mode of plane Poiseuille flow")
ax[1].legend(fontsize=8, loc="lower left"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(A.outdir, "figure_5.png"), dpi=250, bbox_inches="tight"); print("Saved figure_5.png")