# NAVIERMATH v4.0 — Finite-Reynolds Wave Packets in 2D Cavity Flow & FNO Extrapolation Limits
📄 **[Read Full Paper (PDF on Google Drive)](https://drive.google.com/file/d/1MIVoh1izzIzQdOf3aSn_47gsZZN_T5PD/view?usp=sharing)**
Code and reproducible numerical experiments accompanying the independent research paper:

> **Finite-Reynolds Wave Packets in Strain Carriers of Two-Dimensional Cavity Flow and Extrapolation Limits of a Fourier Neural Operator**  
> Muhammed Sefa Süt (December 2026)

## Overview

This repository provides a self-contained staggered MAC–Chorin Navier–Stokes solver, a Chebyshev collocation Orr–Sommerfeld solver, and four numerical experiments:

1. **Lid-Driven Cavity Validation (`test_ghia.py`):** Validates the 2D staggered MAC–Chorin projection solver against Ghia, Ghia & Shin (1982) at $Re = 1000$ on $32^2$, $64^2$, and $128^2$ grids (relative $L^2$ errors $0.1021$, $0.0294$, $0.0038$; mean observed order $2.38$).
2. **Twin-Simulation Wave-Packet Damping (`fig23_twin.py`):** Injects localized divergence-free wave packets ($k_0 = 28$, $\sigma = 0.08$) along the compressive and extensional principal-strain axes of the $Re = 2500$ cavity core at $t_{\text{inj}} = 10$, isolating the signal via baseline subtraction ($\Delta\omega = \omega_{\text{pert}} - \omega_{\text{ctrl}}$). The compressive-to-extensional decay ratio ($0.68$) agrees with Kelvin-mode theory ($0.67$) evaluated at the measured strain rate $\bar{\gamma} = 0.47$.
3. **1D Fourier Neural Operator Extrapolation (`fig4_fno.py`):** Benchmarks a 5-seed 1D FNO ($M = 10$ Fourier modes) against a 2nd-order finite-difference RK4 scheme ($N = 128$) and the best $10$-mode Fourier approximation on an exactly solvable strain-carrier PDE ($\gamma = 1.2$, $Re = 5000$). Demonstrates that the FNO outperforms the best band-limited approximation inside the training window ($t \le 0.65$) and degrades abruptly beyond it.
4. **Predictability Scaling & Orr–Sommerfeld Critical Layer (`fig5_scaling.py`, `osr.py`):** Illustrates the conditional Grönwall–Lyapunov predictability horizon estimate and solves the Orr–Sommerfeld eigenvalue problem for plane Poiseuille flow (recovering $Re_c = 5772.22$ at $\alpha = 1.02056$ and Orszag's benchmark eigenvalue at $Re = 10^4$).

## Repository Structure

```text
.
├── solver.py            # Vectorized 2D staggered MAC–Chorin Navier–Stokes solver (AB2 / SuperLU)
├── osr.py               # Chebyshev collocation Orr–Sommerfeld eigenvalue solver
├── test_ghia.py         # Reproduces Figure 1 & Table 1 (Ghia et al. 1982 benchmark)
├── fig23_twin.py        # Reproduces Figures 2 & 3 (twin-simulation baseline subtraction & I_SM)
├── fig4_fno.py          # Reproduces Figure 4 & Table 2 (1D FNO vs. FD & best 10-mode)
├── fig5_scaling.py      # Reproduces Figure 5 (predictability scaling & Poiseuille TS modes)
├── main.tex             # LaTeX source of the manuscript
├── figure_1.png ... figure_5.png
├── requirements.txt
└── README.md
```

## Installation

Python 3.10+ is recommended. Install the required packages via:

```bash
pip install -r requirements.txt
```

## Reproducing Figures and Tables

Run each script from the repository root to regenerate the corresponding figures and terminal tables:

```bash
python test_ghia.py       # Generates figure_1.png and Table 1 values
python fig23_twin.py      # Generates figure_2.png and figure_3.png
python fig4_fno.py        # Generates figure_4.png and prints Table 2 LaTeX rows
python fig5_scaling.py    # Generates figure_5.png and Orr–Sommerfeld diagnostics
```

## Citation

If you use this code or find the study useful, please cite:

```bibtex
@misc{sut2026naviermath,
  author       = {Muhammed Sefa S{\"u}t},
  title        = {Finite-Reynolds Wave Packets in Strain Carriers of Two-Dimensional Cavity Flow and Extrapolation Limits of a Fourier Neural Operator},
  year         = {2026},
  month        = {dec},
  howpublished = {\url{https://github.com/h5rsn6dvp8-beep/navier-stokes-research}},
  note         = {Code: NAVIERMATH v4.0}
}
```

## License

This project is released under the MIT License.
