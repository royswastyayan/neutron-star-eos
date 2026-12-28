import os
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from src.solver import (
    polytrope_p_from_eps,
    rhs_polytrope,
    solve_polytrope,
    solve_polytrope_fast,
    sweep_polytrope_fast,
)
from src.units import geom_mass_to_msun


def get_cpu_name():

    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def solve_polytrope_scipy(eps_c, K=100.0, gamma=2.0, relativistic=True, r0=1e-5, r_max=50.0):

    P_c = float(polytrope_p_from_eps(eps_c, K, gamma))
    m0 = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    P_stop = 1e-10 * P_c

    def ode_rhs(r, y):
        dm_dr, dP_dr = rhs_polytrope(r, y[0], y[1], K=K, gamma=gamma, relativistic=relativistic)
        return [dm_dr, dP_dr]

    def surface_event(r, y):
        return y[1] - P_stop

    surface_event.terminal = True
    surface_event.direction = -1

    sol = solve_ivp(
        ode_rhs,
        t_span=(r0, r_max),
        y0=[m0, P_c],
        method="RK45",
        events=surface_event,
        rtol=1e-10,
        atol=[1e-12, 1e-4 * P_stop],
    )

    if sol.status != 1 or len(sol.t_events[0]) == 0:
        raise RuntimeError(f"solve_ivp failed to reach surface: {sol.message}")

    R_km = float(sol.t_events[0][0])
    M_geom = float(sol.y_events[0][0][0])
    return R_km, geom_mass_to_msun(M_geom)


def run_validation():
    K, gamma, eps_c = 100.0, 2.0, 1e-3


    R_exact = np.sqrt(np.pi * K / 2.0)
    M_exact = geom_mass_to_msun(np.sqrt(2.0 * np.pi) * (K ** 1.5) * eps_c)
    R_n, M_n, _, _, _ = solve_polytrope(eps_c, K=K, gamma=gamma, relativistic=False)
    print("=== 1. Analytic Lane-Emden n=1 Benchmark ===")
    print(f"Newtonian R={R_n:.6f} km (exact={R_exact:.6f}, rel err={abs(R_n - R_exact) / R_exact:.2e})")
    print(f"Newtonian M={M_n:.6f} M_sun (exact={M_exact:.6f}, rel err={abs(M_n - M_exact) / M_exact:.2e})\n")


    print("=== 2. Step-Size Convergence Check (TOV, eps_c = 1e-3 km^-2) ===")
    results = []
    for s in [1.0, 0.5, 0.25]:
        R, M, r_arr, _, _ = solve_polytrope(
            eps_c,
            K=K,
            gamma=gamma,
            relativistic=True,
            step_frac=0.02 * s,
            dr_min=2e-4 * s,
            dr_max=0.10 * s,
        )
        results.append((s, len(r_arr) - 1, R, M))
        print(f"scale={s:4.2f} | steps={len(r_arr) - 1:5d} | R={R:.8f} km | M={M:.8f} M_sun")

    dR_coarse = abs(results[1][2] - results[0][2])
    dR_fine = abs(results[2][2] - results[1][2])
    print(f"Delta R ratio (expect ~16 for RK4): {dR_coarse / dR_fine:.2f}\n")


    print("=== 3. Custom RK4 vs. SciPy solve_ivp (Target rel err < 1e-4) ===")
    for label, rel in [("Newtonian", False), ("TOV (GR) ", True)]:
        R_rk4, M_rk4 = solve_polytrope_fast(eps_c, K=K, gamma=gamma, relativistic=rel)
        R_ref, M_ref = solve_polytrope_scipy(eps_c, K=K, gamma=gamma, relativistic=rel)
        err_R = abs(R_rk4 - R_ref) / R_ref
        err_M = abs(M_rk4 - M_ref) / M_ref
        print(f"{label} | R err={err_R:.2e} | M err={err_M:.2e}")
        assert err_R < 1e-4 and err_M < 1e-4

    print("Validation passed.\n")


def run_benchmark_and_sweep(fig_dir="figures"):
    K, gamma = 100.0, 2.0
    eps_grid = np.logspace(np.log10(1e-4), np.log10(2e-2), 100)


    _ = sweep_polytrope_fast(eps_grid[:2], K=K, gamma=gamma, relativistic=True)


    t0 = time.perf_counter()
    R_tov, M_tov = sweep_polytrope_fast(eps_grid, K=K, gamma=gamma, relativistic=True)
    dt = time.perf_counter() - t0

    R_newt, M_newt = sweep_polytrope_fast(eps_grid, K=K, gamma=gamma, relativistic=False)

    print("=== 4. Numba @njit Performance Benchmark ===")
    print(f"Hardware           : {get_cpu_name()}")
    print(f"100-star TOV sweep : {dt * 1e3:.2f} ms ({dt:.4f} s) [target < 0.1 s]\n")


    def neg_mass(log10_eps_c):
        _, mass = solve_polytrope_fast(10.0 ** log10_eps_c, K=K, gamma=gamma, relativistic=True)
        return -mass

    res = minimize_scalar(
        neg_mass,
        bounds=(np.log10(1e-4), np.log10(2e-2)),
        method="bounded",
        options={"xatol": 1e-9},
    )
    eps_c_max = 10.0 ** res.x
    R_at_max, M_max = solve_polytrope_fast(eps_c_max, K=K, gamma=gamma, relativistic=True)

    print("=== 5. Relativistic Maximum Mass (Gamma = 2, K = 100 km^2) ===")
    print(f"M_max           = {M_max:.6f} M_sun")
    print(f"R(M_max)        = {R_at_max:.6f} km")
    print(f"eps_c(M_max)    = {eps_c_max:.6e} km^-2\n")


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    stable = eps_grid <= eps_c_max
    unstable = eps_grid >= eps_c_max


    ax1.semilogx(eps_grid, M_newt, "--", color="tab:gray", lw=1.8, label="Newtonian")
    ax1.semilogx(eps_grid[stable], M_tov[stable], "-", color="tab:blue", lw=2.2, label="TOV (stable, $dM/d\\epsilon_c > 0$)")
    ax1.semilogx(eps_grid[unstable], M_tov[unstable], ":", color="tab:red", lw=2.2, label="TOV (unstable, $dM/d\\epsilon_c < 0$)")
    ax1.plot(eps_c_max, M_max, "ko", ms=6, zorder=5, label=f"$M_{{\\max}} = {M_max:.3f}\\,M_\\odot$")
    ax1.axvspan(eps_c_max, eps_grid[-1], color="tab:red", alpha=0.10, label="Radially unstable region")
    ax1.set_ylim(0.0, 2.5)
    ax1.set_xlabel(r"Central energy density $\epsilon_c$ [$\mathrm{km}^{-2}$]")
    ax1.set_ylabel(r"Gravitational mass $M$ [$M_\odot$]")
    ax1.set_title(r"Mass vs. Central Density ($\Gamma=2, K=100\,\mathrm{km}^2$)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")


    R_exact = np.sqrt(np.pi * K / 2.0)
    ax2.axvline(R_exact, color="tab:gray", ls="--", lw=1.8, label=f"Newtonian ($R={R_exact:.2f}$ km)")
    ax2.plot(R_tov[stable], M_tov[stable], "-", color="tab:blue", lw=2.2, label="TOV (stable)")
    ax2.plot(R_tov[unstable], M_tov[unstable], ":", color="tab:red", lw=2.2, label="TOV (unstable)")
    ax2.plot(R_at_max, M_max, "ko", ms=6, zorder=5)
    ax2.set_ylim(0.0, 2.5)
    ax2.set_xlim(6.0, 14.0)
    ax2.set_xlabel(r"Radius $R$ [km]")
    ax2.set_ylabel(r"Gravitational mass $M$ [$M_\odot$]")
    ax2.set_title("Mass–Radius Relation (GR vs. Newtonian)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "level1_sweep_stability.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_interior_profiles(fig_dir="figures"):
    K, gamma = 100.0, 2.0
    densities = [3e-4, 1e-3, 3e-3]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for eps_c, col in zip(densities, colors):
        label_eps = rf"$\epsilon_c = {eps_c:.0e}\,\mathrm{{km}}^{{-2}}$"


        _, _, r_n, m_n, P_n = solve_polytrope(eps_c, K=K, gamma=gamma, relativistic=False)
        ax1.plot(r_n, P_n / P_n[0], "--", color=col, lw=1.6, alpha=0.8)
        ax2.plot(r_n, geom_mass_to_msun(m_n), "--", color=col, lw=1.6, alpha=0.8)


        _, _, r_t, m_t, P_t = solve_polytrope(eps_c, K=K, gamma=gamma, relativistic=True)
        ax1.plot(r_t, P_t / P_t[0], "-", color=col, lw=2.2, label=label_eps)
        ax2.plot(r_t, geom_mass_to_msun(m_t), "-", color=col, lw=2.2, label=label_eps)


    for ax in (ax1, ax2):
        ax.plot([], [], "k-", lw=2.2, label="TOV (GR)")
        ax.plot([], [], "k--", lw=1.6, label="Newtonian")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel(r"Radius $r$ [km]")

    ax1.set_ylabel(r"Normalized pressure $P(r) / P_c$")
    ax1.set_title("Interior Pressure Profiles")
    ax1.legend(fontsize=8.5)

    ax2.set_ylabel(r"Enclosed mass $m(r)$ [$M_\odot$]")
    ax2.set_title("Enclosed Mass Profiles")
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "level1_profiles.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    run_validation()
    plot_interior_profiles()
    run_benchmark_and_sweep()
