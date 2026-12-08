# fig1_ghia.py
# NAVIERMATH v4.0 - Figure 1: Ghia Benchmark & Grid Convergence (Real Solver)

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from solver import FlowState

RE, TMAX = 1000.0, 50.0

# Ghia et al. (1982) reference vertical centerline (x = 0.5) data
ghia_y = np.array([0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 
                   0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0])
ghia_u = np.array([0.0, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805, -0.10648, 
                   -0.06080, 0.05702, 0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928, 1.0])

results, errors = {}, {}
print("[NAVIERMATH] Running Ghia Benchmark grid convergence (N=32, 64, 128)...")

for N in (32, 64, 128):
    s = FlowState(N=N, Re=RE)
    dt = 0.25 / N
    s.run(t_end=TMAX, dt=dt)
    
    y = np.concatenate(([0.0], (np.arange(N) + 0.5) / N, [1.0]))
    u = np.concatenate(([0.0], s.u[N // 2, :], [1.0]))
    results[N] = (y, u)
    
    u_interp = CubicSpline(y, u)(ghia_y)
    errors[N] = np.linalg.norm(u_interp - ghia_u) / np.linalg.norm(ghia_u)
    print(f"  -> N = {N:4d} | Rel L2 Error = {errors[N]:.4f}")

p_obs = np.log2(errors[32] / errors[64])
print(f"[NAVIERMATH] Observed Convergence Rate p_obs(32->64) = {p_obs:.2f}")

# Generate and save Figure 1 graph
fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
colors = {32: "grey", 64: "tab:blue", 128: "tab:purple"}
for N in (32, 64, 128):
    ax.plot(results[N][1], results[N][0], color=colors[N], linewidth=1.8, label=f"MAC {N}x{N} ($L^2$ err={errors[N]:.4f})")
ax.plot(ghia_u, ghia_y, "ko", markersize=6, label="Ghia et al. (1982) [Re=1000]")

ax.set_xlabel("Vertical Centerline Velocity $u(0.5, y)$", fontsize=11)
ax.set_ylabel("Coordinate $y$", fontsize=11)
ax.set_title("Figure 1: Grid Convergence & Ghia Benchmark Validation", fontsize=12, fontweight='bold')
ax.legend(frameon=True, fontsize=10)
ax.grid(True, linestyle='--', alpha=0.5)

fig.savefig("figure_1.png", dpi=300, bbox_inches="tight")
plt.close()
print("[NAVIERMATH] Figure 1 successfully generated and saved as 'figure_1.png' in D:\\work!")