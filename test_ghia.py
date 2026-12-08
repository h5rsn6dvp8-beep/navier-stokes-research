import numpy as np, time, sys
from scipy.interpolate import CubicSpline
from solver import FlowState
gy = np.array([0,.0547,.0625,.0703,.1016,.1719,.2813,.4531,.5,.6172,.7344,.8516,.9531,.9609,.9688,.9766,1.0])
gu = np.array([0,-.18109,-.20196,-.22220,-.29730,-.38289,-.27805,-.10648,-.06080,.05702,.18719,.33304,.46604,.51117,.57492,.65928,1.0])
Ns = [int(a) for a in sys.argv[1:]] or [32, 64]
err = {}
for N in Ns:
    t0 = time.time(); s = FlowState(N, 1000.0); dt = 0.25 / N
    prev = None
    for k in range(int(np.ceil(50.0 / dt))):
        s.step(dt)
    y = np.concatenate(([0], (np.arange(N) + .5) / N, [1])); u = np.concatenate(([0], s.u[N // 2, :], [1]))
    err[N] = np.linalg.norm(CubicSpline(y, u)(gy) - gu) / np.linalg.norm(gu)
    print(f"N={N} err={err[N]:.4f} umin={u.min():.4f} maxdiv={s.divergence_max():.2e} time={time.time()-t0:.1f}s", flush=True)
ks = sorted(err)
for a, b in zip(ks[:-1], ks[1:]): print(f"p_obs({a}->{b}) = {np.log2(err[a]/err[b]):.2f}")
