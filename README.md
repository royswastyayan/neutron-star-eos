# Neutron Star Structure & Equation of State Screening (TOV Solver)

A numerical astrophysics project solving the Tolman–Oppenheimer–Volkoff (TOV) equations of relativistic hydrostatic equilibrium in geometric units ($G = c = 1$) using a custom, Numba-accelerated adaptive 4th-order Runge–Kutta (RK4) integrator. The codebase validates the solver against analytical and SciPy benchmarks on a toy polytrope (Level 1), then integrates four tabulated nuclear Equations of State (`SLy4`, `APR4`, `MPA1`, `MS1`), tests causality, and screens their Mass–Radius ($M$–$R$) sequences against pulsar, NICER, and GW170817 observations (Level 2).

![Neutron Star Mass–Radius Curves vs. Astrophysical Constraints](figures/level2_mr_screening.png)

---

## Repository Structure

```text
neutron-star-eos/
├── data/
│   ├── eos_SLy4.csv                    # Tabulated piecewise-polytrope EoS (Read et al. 2009)
│   ├── eos_APR4.csv
│   ├── eos_MPA1.csv
│   ├── eos_MS1.csv
│   └── observational_constraints.json  # PSR J0740+6620, NICER, and GW170817 constraints
├── figures/
│   ├── level1_profiles.png             # Newtonian vs. TOV interior P(r) and m(r) profiles
│   ├── level1_sweep_stability.png      # Level 1 M(eps_c) stability diagram and M–R curve
│   ├── level2_mr_screening.png         # Flagship 4-EoS M–R observational screening plot
│   └── level2_eos_causality.png        # P(eps) curves and core sound speed c_s^2 / c^2
├── scripts/
│   ├── run_level1.py                   # Validation checks, Numba benchmark, and Level 1 plots
│   └── run_level2.py                   # 4-EoS sweeps, causality tests, screening, and plots
├── src/
│   ├── units.py                        # Nuclear (MeV fm^-3), CGS, and geometric (km) conversions
│   ├── eos.py                          # Log-log PCHIP/CubicSpline interpolation & causality check
│   └── solver.py                       # Adaptive RK4 Newtonian/TOV solvers (Python + @njit)
└── README.md
```

---

## Quickstart & Reproduction

Requires Python 3.10+ with `numpy`, `scipy`, `numba`, and `matplotlib`.

```bash
git clone [https://github.com/royswastyayan/neutron-star-eos.git](https://github.com/royswastyayan/neutron-star-eos.git)
cd neutron-star-eos

python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy numba matplotlib
```

Run the full verification suites and regenerate all figures from scratch:

```bash
# Optional unit-conversion and EoS interpolation checks
python -m src.units
python -m src.eos

# Level 1: Lane-Emden benchmark, convergence, solve_ivp check, Numba timing, and plots
python -m scripts.run_level1

# Level 2: Tabulated TOV sweeps, causality verdicts, observational screening, and plots
python -m scripts.run_level2
```

---

## Level 1: Solver Validation & Performance

All benchmarks below use the baseline energy-density polytrope $P = K\epsilon^\Gamma$ with $\Gamma = 2$, $K = 100\,\mathrm{km}^2$, starting at $r_0 = 10^{-5}\,\mathrm{km}$ with pressure-scale-height adaptive stepping and linear surface interpolation at $P_{\text{stop}} = 10^{-10} P_c$.

| Check | Result | Target / Reference |
| :--- | :--- | :--- |
| **Newtonian Lane–Emden $n=1$ ($\epsilon_c = 10^{-3}\,\mathrm{km}^{-2}$)** | $R = 12.533030\,\mathrm{km}$ (rel err `8.90e-06`)<br>$M = 1.697538\,M_\odot$ (rel err `2.78e-07`) | $R_{\text{exact}} = 12.533141\,\mathrm{km}$<br>$M_{\text{exact}} = 1.697539\,M_\odot$ |
| **TOV Step-Size Convergence** | $\Delta R_{\text{coarse}} / \Delta R_{\text{fine}} = 16.33$ | $\approx 16$ ($\mathcal{O}(h^4)$ RK4 scaling) |
| **vs. `scipy.integrate.solve_ivp` (`RK45`)** | TOV rel err: `5.08e-07` ($R$), `1.54e-07` ($M$)<br>Newtonian rel err: `1.10e-06` ($R$), `2.77e-07` ($M$) | `< 1e-4` |
| **Numba `@njit` 100-Star TOV Sweep** | `24.89 ms` (`0.0249 s`) post warm-up | `< 0.1 s` (AMD Ryzen 7 PRO 8840U) |
| **Relativistic Maximum Mass ($M_{\max}$)** | $M_{\max} = 1.351196\,M_\odot$, $R = 7.530048\,\mathrm{km}$ | $\epsilon_c(M_{\max}) = 4.205290 \times 10^{-3}\,\mathrm{km}^{-2}$ |

---

## Level 2: Tabulated Nuclear EoS & Observational Screening

Each tabulated EoS is interpolated in $(\log_{10}\epsilon, \log_{10} P)$ space using `PchipInterpolator` to prevent $C^2$ spline overshoot across piecewise-polytrope segment joints (where `CubicSpline` deviates by up to $|\Delta c_s^2| = 0.0390$ on `MS1`), then pre-sampled onto an 8,000-point grid for `@njit` lookup (round-trip relative error $\le 2.63 \times 10^{-15}$). Surface-floor clamping at $P_{\text{surface,min}} = 1.568 \times 10^{-14}\,\mathrm{km}^{-2}$ was verified via step halving on `SLy4` at $1.4\,M_\odot$ (rel $\Delta R = 5.92 \times 10^{-9}$, rel $\Delta M = 8.41 \times 10^{-8}$).

### Screening Results

| EoS | $M_{\max}$ ($M_\odot$) | $R_{1.4}$ (km) | PSR J0740+6620 ($\ge 2.01\,M_\odot$) | NICER J0030 ($\chi^2 \le 5.99$) | NICER J0740 ($\chi^2 \le 5.99$) | GW170817 ($11.9 \pm 1.4\,\mathrm{km}$) | Causality ($c_s \le c$) | Overall Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **SLy4** | `2.0485` | `11.6765` | PASS | PASS (`1.41`) | PASS (`3.78`) | PASS | Marginal (`0.06%`) | **VIABLE** |
| **APR4** | `2.1880` | `11.2923` | PASS | PASS (`2.27`) | PASS (`2.40`) | PASS | Acausal in stable branch | **Obs PASS (acausal)** |
| **MPA1** | `2.4566` | `12.3997` | PASS | PASS (`0.28`) | PASS (`0.00`) | PASS | Acausal in stable branch | **Obs PASS (acausal)** |
| **MS1** | `2.7532` | `14.8724` | PASS | PASS (`2.62`) | PASS (`4.95`) | FAIL | Causal throughout | **EXCLUDED (obs)** |

### Key Conclusions & Scope Caveat

* **Compactness rules out ultra-stiff models:** `MS1` remains causal throughout and easily exceeds the $2\,M_\odot$ pulsar floor, but its $1.4\,M_\odot$ radius ($14.87\,\mathrm{km}$) is excluded by GW170817 ($10.5\text{–}13.3\,\mathrm{km}$).
* **Moderate-stiffness models pass observations:** `SLy4`, `APR4`, and `MPA1` clear all four astrophysical constraints, with `SLy4` reaching $c_s = c$ right at its collapse threshold ($\epsilon_{\text{causal}} = 1606.2$ vs. $\epsilon_c(M_{\max}) = 1605.2\,\mathrm{MeV\,fm}^{-3}$). Both `APR4` and `MPA1` turn acausal inside their stable branches ($\sim 1004\text{–}1010\,\mathrm{MeV\,fm}^{-3}$), reflecting high-density extrapolation limits of non-relativistic nuclear potentials.
* **Methodological note:** This table represents an exploratory screening test rather than a formal joint Bayesian inference—the constraints combine 68%, 90%, and 95% credible regions, approximate NICER posteriors as uncorrelated 2D Gaussians, and reuse the radio mass of PSR J0740+6620 as NICER's mass prior.

---

## References

* Read, J. S., Lackey, B. D., Owen, B. J., & Friedman, J. L. (2009), *Constraints on a phenomenologically parameterized neutron-star equation of state*, Phys. Rev. D **79**, 124032.
* Abbott, B. P. et al. (LIGO Scientific & Virgo Collaborations) (2018), *GW170817: Measurements of Neutron Star Radii and Equation of State*, Phys. Rev. Lett. **121**, 161101.
* Miller, M. C. et al. (2019), *PSR J0030+0451 Mass and Radius from NICER Data and Implications for the Properties of Neutron Star Matter*, ApJL **887**, L24.
* Riley, T. E. et al. (2021), *A NICER View of the Massive Pulsar PSR J0740+6620 Informed by Radio Timing and XMM-Newton Spectroscopy*, ApJL **918**, L27.
* Fonseca, E. et al. (2021), *Refined Mass and Geometric Measurements of the High-Mass PSR J0740+6620*, ApJL **915**, L12.
