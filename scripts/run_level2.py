import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.eos import EOS_NAMES, load_eos
from src.solver import solve_tabulated_fast, sweep_tabulated_fast
from src.units import geom_to_mev_fm3, mev_fm3_to_geom


def load_constraints(filepath="data/observational_constraints.json"):
    """Load observational constraint parameters from the starter JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def analyze_eos(eos, n_stars=150):
    """Sweep central densities, find M_max, R_1.4, and causality verdict."""
    eps_min = mev_fm3_to_geom(150.0)
    eps_max = 0.999 * eos.eps_max
    eps_grid = np.logspace(np.log10(eps_min), np.log10(eps_max), n_stars)

    radii, masses = sweep_tabulated_fast(
        eps_grid, eos.log10_eps_grid, eos.log10_P_grid, eos.P_surface_min
    )


    local_peaks = np.where((masses[1:-1] >= masses[:-2]) & (masses[1:-1] > masses[2:]))[0] + 1
    peak_idx = int(local_peaks[0]) if len(local_peaks) > 0 else int(np.argmax(masses))

    lo_idx = max(0, peak_idx - 2)
    hi_idx = min(len(eps_grid) - 1, peak_idx + 2)

    def neg_mass(log10_eps):
        _, m = solve_tabulated_fast(
            10.0 ** log10_eps, eos.log10_eps_grid, eos.log10_P_grid, eos.P_surface_min
        )
        return -m

    res = minimize_scalar(
        neg_mass,
        bounds=(np.log10(eps_grid[lo_idx]), np.log10(eps_grid[hi_idx])),
        method="bounded",
        options={"xatol": 1e-9},
    )
    eps_c_max = 10.0 ** res.x
    R_at_max, M_max = solve_tabulated_fast(
        eps_c_max, eos.log10_eps_grid, eos.log10_P_grid, eos.P_surface_min
    )


    stable_mask = eps_grid < eps_c_max
    eps_stable = np.append(eps_grid[stable_mask], eps_c_max)
    R_stable = np.append(radii[stable_mask], R_at_max)
    M_stable = np.append(masses[stable_mask], M_max)

    unstable_mask = eps_grid > eps_c_max
    R_unstable = np.insert(radii[unstable_mask], 0, R_at_max)
    M_unstable = np.insert(masses[unstable_mask], 0, M_max)


    cross_idx = np.where((M_stable[:-1] <= 1.4) & (M_stable[1:] >= 1.4))[0]
    if len(cross_idx) == 0:
        raise RuntimeError(f"Could not bracket M = 1.4 M_sun on stable branch for {eos.name}.")

    i_cross = int(cross_idx[0])

    def mass_minus_14(log10_eps):
        _, m = solve_tabulated_fast(
            10.0 ** log10_eps, eos.log10_eps_grid, eos.log10_P_grid, eos.P_surface_min
        )
        return m - 1.4

    root_log_eps = brentq(
        mass_minus_14,
        np.log10(eps_stable[i_cross]),
        np.log10(eps_stable[i_cross + 1]),
        xtol=1e-11,
    )
    eps_c_14 = 10.0 ** root_log_eps
    R_14, _ = solve_tabulated_fast(
        eps_c_14, eos.log10_eps_grid, eos.log10_P_grid, eos.P_surface_min
    )


    if eos.eps_causal is None:
        causal_verdict = "Causal throughout"
    else:
        rel_gap = abs(eos.eps_causal - eps_c_max) / eps_c_max
        if rel_gap < 0.005:
            causal_verdict = f"Marginal ({rel_gap * 100:.2f}%)"
        elif eos.eps_causal < eps_c_max:
            causal_verdict = "Acausal (stable)"
        else:
            causal_verdict = "Causal up to M_max"

    return {
        "name": eos.name,
        "eos": eos,
        "R_stable": R_stable,
        "M_stable": M_stable,
        "R_unstable": R_unstable,
        "M_unstable": M_unstable,
        "eps_c_max": eps_c_max,
        "M_max": M_max,
        "R_at_max": R_at_max,
        "eps_c_14": eps_c_14,
        "R_14": R_14,
        "eps_causal": eos.eps_causal,
        "causal_verdict": causal_verdict,
    }


def min_nicer_chi2(R_stable, M_stable, nicer_entry, n_dense=5000):

    R0 = nicer_entry["R_km"]
    sR = nicer_entry["sigma_R_km"]
    M0 = nicer_entry["M_Msun"]
    sM = nicer_entry["sigma_M_Msun"]

    M_dense = np.linspace(M_stable[0], M_stable[-1], n_dense)
    R_dense = np.interp(M_dense, M_stable, R_stable)
    chi2 = ((R_dense - R0) / sR) ** 2 + ((M_dense - M0) / sM) ** 2
    return float(np.min(chi2))


def screen_against_observations(results, constraints):

    m_floor = constraints["pulsar_mass_floor"]["band_1sigma_Msun"][0]
    j0030 = constraints["nicer"]["PSR_J0030+0451"]
    j0740 = constraints["nicer"]["PSR_J0740+6620"]
    chi2_95_j0030 = j0030["ellipses"]["2sigma"]["delta_chi2"]
    chi2_95_j0740 = j0740["ellipses"]["2sigma"]["delta_chi2"]
    gw_R = constraints["gw170817"]["radius_1p4"]["R_km"]
    gw_hw = constraints["gw170817"]["radius_1p4"]["half_width_km"]

    print("\n=== Observational Screening Verdicts (Level 2) ===")
    header = (
        f"{'EoS':<6} {'M_max>=2.01':<12} {'J0030 chi2':<14} "
        f"{'J0740 chi2':<14} {'GW170817 R1.4':<15} {'Causality':<18} {'Overall'}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        pass_pulsar = r["M_max"] >= m_floor
        chi2_0030 = min_nicer_chi2(r["R_stable"], r["M_stable"], j0030)
        chi2_0740 = min_nicer_chi2(r["R_stable"], r["M_stable"], j0740)
        pass_0030 = chi2_0030 <= chi2_95_j0030
        pass_0740 = chi2_0740 <= chi2_95_j0740
        pass_gw = abs(r["R_14"] - gw_R) <= gw_hw

        obs_pass = pass_pulsar and pass_0030 and pass_0740 and pass_gw
        if not obs_pass:
            overall = "EXCLUDED (obs)"
        elif "Acausal" in r["causal_verdict"]:
            overall = "Obs PASS (acausal)"
        else:
            overall = "VIABLE"

        s_pul = f"{'PASS' if pass_pulsar else 'FAIL'} ({r['M_max']:.2f})"
        s_0030 = f"{'PASS' if pass_0030 else 'FAIL'} ({chi2_0030:.2f})"
        s_0740 = f"{'PASS' if pass_0740 else 'FAIL'} ({chi2_0740:.2f})"
        s_gw = f"{'PASS' if pass_gw else 'FAIL'} ({r['R_14']:.2f})"

        print(
            f"{r['name']:<6} {s_pul:<12} {s_0030:<14} {s_0740:<14} "
            f"{s_gw:<15} {r['causal_verdict']:<18} {overall}"
        )


def plot_mr_screening(results, constraints, fig_dir="figures"):

    fig, ax = plt.subplots(figsize=(8.6, 6.2))

    pf = constraints["pulsar_mass_floor"]
    ax.axhspan(
        pf["band_2sigma_Msun"][0],
        pf["band_2sigma_Msun"][1],
        color="gray",
        alpha=0.10,
        zorder=1,
    )
    ax.axhspan(
        pf["band_1sigma_Msun"][0],
        pf["band_1sigma_Msun"][1],
        color="gray",
        alpha=0.22,
        zorder=1,
        label=rf"PSR J0740+6620 mass ($2.08 \pm 0.07\,M_\odot$, $1\sigma$/$2\sigma$)",
    )
    ax.axhline(pf["M_Msun"], color="dimgray", ls=":", lw=1.0, zorder=1)

    nicer_styles = [
        ("PSR_J0030+0451", "mediumpurple", "NICER J0030+0451 (68%/95%)"),
        ("PSR_J0740+6620", "teal", "NICER J0740+6620 (68%/95%)"),
    ]
    for key, color, label in nicer_styles:
        entry = constraints["nicer"][key]
        for level, alpha_fill, ls in [("2sigma", 0.14, "--"), ("1sigma", 0.30, "-")]:
            e = entry["ellipses"][level]
            patch = Ellipse(
                xy=(e["center_R_km"], e["center_M_Msun"]),
                width=2.0 * e["semi_major"],
                height=2.0 * e["semi_minor"],
                angle=e["angle_deg"],
                facecolor=color,
                edgecolor=color,
                alpha=alpha_fill,
                lw=1.4,
                ls=ls,
                zorder=2,
            )
            ax.add_patch(patch)
            outline = Ellipse(
                xy=(e["center_R_km"], e["center_M_Msun"]),
                width=2.0 * e["semi_major"],
                height=2.0 * e["semi_minor"],
                angle=e["angle_deg"],
                facecolor="none",
                edgecolor=color,
                lw=1.3,
                ls=ls,
                zorder=2,
                label=label if level == "1sigma" else None,
            )
            ax.add_patch(outline)

    gw = constraints["gw170817"]["radius_1p4"]
    ax.errorbar(
        gw["R_km"],
        1.4,
        xerr=gw["half_width_km"],
        fmt="s",
        color="black",
        ecolor="black",
        ms=5.5,
        elinewidth=2.2,
        capsize=5,
        zorder=5,
        label=r"GW170817 $R_{1.4} = 11.9 \pm 1.4\,\mathrm{km}$ (90%)",
    )

    colors = {
        "SLy4": "tab:blue",
        "APR4": "tab:orange",
        "MPA1": "tab:green",
        "MS1": "tab:red",
    }
    for r in results:
        col = colors[r["name"]]
        ax.plot(
            r["R_stable"],
            r["M_stable"],
            "-",
            color=col,
            lw=2.3,
            zorder=4,
            label=rf"{r['name']} ($M_{{\max}}={r['M_max']:.2f}\,M_\odot$, $R_{{1.4}}={r['R_14']:.2f}\,\mathrm{{km}}$)",
        )
        ax.plot(r["R_unstable"], r["M_unstable"], "--", color=col, lw=1.4, alpha=0.75, zorder=3)
        ax.plot(r["R_at_max"], r["M_max"], "o", color=col, ms=5.5, mec="black", mew=0.6, zorder=6)

    ax.set_xlim(8.5, 16.5)
    ax.set_ylim(0.5, 2.95)
    ax.set_xlabel(r"Radius $R$ [km]", fontsize=11)
    ax.set_ylabel(r"Gravitational mass $M$ [$M_\odot$]", fontsize=11)
    ax.set_title("Neutron Star Mass–Radius Curves vs. Astrophysical Constraints", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "level2_mr_screening.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


def plot_eos_and_causality(results, fig_dir="figures"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    colors = {
        "SLy4": "tab:blue",
        "APR4": "tab:orange",
        "MPA1": "tab:green",
        "MS1": "tab:red",
    }

    for r in results:
        eos = r["eos"]
        col = colors[r["name"]]

        ax1.loglog(eos.eps_mev, eos.P_mev, "-", color=col, lw=2.0, label=r["name"])

        eps_core_mev = np.linspace(150.0, 2000.0, 600)
        eps_core_geom = mev_fm3_to_geom(eps_core_mev)
        valid = eps_core_geom <= eos.eps_max
        cs2 = eos.sound_speed_sq(eps_core_geom[valid])
        ax2.plot(eps_core_mev[valid], cs2, "-", color=col, lw=2.0, label=r["name"])

        ec_max_mev = geom_to_mev_fm3(r["eps_c_max"])
        cs2_at_max = float(eos.sound_speed_sq(r["eps_c_max"]))
        ax2.plot(ec_max_mev, cs2_at_max, "o", color=col, ms=6.0, mec="black", mew=0.7, zorder=5)

    ax1.set_xlim(1e0, 4e3)
    ax1.set_ylim(1e-2, 4e3)
    ax1.set_xlabel(r"Energy density $\epsilon$ [$\mathrm{MeV\,fm}^{-3}$]")
    ax1.set_ylabel(r"Pressure $P$ [$\mathrm{MeV\,fm}^{-3}$]")
    ax1.set_title("Equations of State (Read et al. 2009 Fits)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.axhline(1.0, color="black", ls="--", lw=1.4, label=r"Causality limit ($c_s = c$)")
    ax2.plot([], [], "ko", ms=5.5, label=r"$\epsilon_c(M_{\max})$")
    ax2.set_xlim(150.0, 2000.0)
    ax2.set_ylim(0.0, 1.55)
    ax2.set_xlabel(r"Energy density $\epsilon$ [$\mathrm{MeV\,fm}^{-3}$]")
    ax2.set_ylabel(r"Squared sound speed $c_s^2 / c^2 = dP/d\epsilon$")
    ax2.set_title("Core Sound Speed & Causality Check")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "level2_eos_causality.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    constraints = load_constraints()

    print("=== Level 2: Realistic Tabulated EoS Summary ===")
    print(f"{'EoS':<6} {'M_max [M_sun]':>14} {'R_1.4 [km]':>12} {'eps_c(M_max)':>15} {'eps_causal':>14}  Causality Verdict")
    print("-" * 92)

    results = []
    for name in EOS_NAMES:
        eos = load_eos(name, method="pchip")
        res = analyze_eos(eos)
        results.append(res)

        ec_max_mev = geom_to_mev_fm3(res["eps_c_max"])
        ec_caus_str = (
            f"{geom_to_mev_fm3(res['eps_causal']):8.1f} MeV"
            if res["eps_causal"] is not None
            else "     None     "
        )
        print(
            f"{name:<6} {res['M_max']:14.4f} {res['R_14']:12.4f} "
            f"{ec_max_mev:11.1f} MeV {ec_caus_str:>14}  {res['causal_verdict']}"
        )

    screen_against_observations(results, constraints)
    plot_mr_screening(results, constraints)
    plot_eos_and_causality(results)
