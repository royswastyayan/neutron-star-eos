from dataclasses import dataclass
import os

from numba import njit
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

EOS_NAMES = ("SLy4", "APR4", "MPA1", "MS1")


@dataclass
class TabulatedEoS:


    name: str
    rho_cgs: np.ndarray
    P_mev: np.ndarray
    eps_mev: np.ndarray
    P_geom: np.ndarray
    eps_geom: np.ndarray
    method: str
    master_spline: object
    dlogP_dlogeps: object
    log10_eps_grid: np.ndarray
    log10_P_grid: np.ndarray
    P_surface_min: float
    eps_max: float
    eps_causal: float | None  

    def sound_speed_sq(self, eps_geom_val):

        log_e = np.log10(eps_geom_val)
        log_p = self.master_spline(log_e)
        slope = self.dlogP_dlogeps(log_e)
        return (10.0 ** (log_p - log_e)) * slope


def _read_eos_csv(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        raw_header = f.readline().strip().lstrip("#").strip()
    columns = [c.strip() for c in raw_header.split(",")]
    data = np.loadtxt(filepath, delimiter=",", skiprows=1)

    col_idx = {name: i for i, name in enumerate(columns)}
    return (
        data[:, col_idx["rho_gcm3"]],
        data[:, col_idx["P_MeVfm3"]],
        data[:, col_idx["eps_MeVfm3"]],
        data[:, col_idx["P_geom_km2"]],
        data[:, col_idx["eps_geom_km2"]],
    )


def _find_causality_threshold(eps_geom, P_geom, master_spline, dlogP_dlogeps):

    discrete_cs2 = np.diff(P_geom) / np.diff(eps_geom)
    acausal_idx = np.where(discrete_cs2 > 1.0)[0]
    if len(acausal_idx) == 0:
        return None

    def cs2_minus_one(log_e):
        log_p = float(master_spline(log_e))
        slope = float(dlogP_dlogeps(log_e))
        return (10.0 ** (log_p - log_e)) * slope - 1.0

    i0 = int(acausal_idx[0])
    left_idx = max(0, i0 - 1)
    right_idx = min(len(eps_geom) - 1, i0 + 2)

    log_e_min = np.log10(eps_geom[left_idx])
    log_e_max = np.log10(eps_geom[right_idx])
    sample_grid = np.linspace(log_e_min, log_e_max, 500)
    vals = np.array([cs2_minus_one(x) for x in sample_grid])

    crossings = np.where((vals[:-1] <= 0.0) & (vals[1:] > 0.0))[0]
    if len(crossings) == 0:
        return float(eps_geom[i0])

    c_idx = int(crossings[0])
    root_log_e = brentq(cs2_minus_one, sample_grid[c_idx], sample_grid[c_idx + 1], xtol=1e-12)
    return float(10.0 ** root_log_e)


def load_eos(name, data_dir="data", method="pchip", n_grid=8000):
    """Load an EoS CSV, build its master spline, and precompute dense @njit lookup arrays."""
    filepath = os.path.join(data_dir, f"eos_{name}.csv")
    rho_cgs, P_mev, eps_mev, P_geom, eps_geom = _read_eos_csv(filepath)


    if not (np.all(np.diff(eps_geom) > 0.0) and np.all(np.diff(P_geom) > 0.0)):
        raise ValueError(f"EoS table {name} is not strictly increasing in (eps, P).")

    log10_eps_raw = np.log10(eps_geom)
    log10_P_raw = np.log10(P_geom)

    if method.lower() == "pchip":
        master_spline = PchipInterpolator(log10_eps_raw, log10_P_raw)
    elif method.lower() == "cubic":
        master_spline = CubicSpline(log10_eps_raw, log10_P_raw)
    else:
        raise ValueError(f"Unknown interpolation method '{method}'. Use 'pchip' or 'cubic'.")

    dlogP_dlogeps = master_spline.derivative()


    log10_eps_grid = np.linspace(log10_eps_raw[0], log10_eps_raw[-1], n_grid)
    log10_P_grid = master_spline(log10_eps_grid)

    if not np.all(np.diff(log10_P_grid) > 0.0):
        raise ValueError(
            f"Interpolant '{method}' produced non-monotonic log10(P) on EoS {name}."
        )

    eps_causal = _find_causality_threshold(eps_geom, P_geom, master_spline, dlogP_dlogeps)

    return TabulatedEoS(
        name=name,
        rho_cgs=rho_cgs,
        P_mev=P_mev,
        eps_mev=eps_mev,
        P_geom=P_geom,
        eps_geom=eps_geom,
        method=method.lower(),
        master_spline=master_spline,
        dlogP_dlogeps=dlogP_dlogeps,
        log10_eps_grid=log10_eps_grid,
        log10_P_grid=log10_P_grid,
        P_surface_min=float(P_geom[0]),
        eps_max=float(eps_geom[-1]),
        eps_causal=eps_causal,
    )


@njit
def interp_p_from_eps(eps_geom, log10_eps_grid, log10_P_grid):
    """Numba-compiled forward lookup P(eps) in geometric units (km^-2)."""
    if eps_geom <= 0.0:
        return 0.0
    log_e = np.log10(eps_geom)
    log_p = np.interp(log_e, log10_eps_grid, log10_P_grid)
    return 10.0 ** log_p


@njit
def interp_eps_from_p(P_geom, log10_eps_grid, log10_P_grid, P_surface_min):
    """Numba-compiled inverse lookup eps(P) in geometric units (km^-2).

    Clamps P to max(P, P_surface_min) before taking log10(P), implementing the
    constant-floor surface extension specified in Guide L2.
    """
    P_clamped = P_geom if P_geom > P_surface_min else P_surface_min
    log_p = np.log10(P_clamped)
    log_e = np.interp(log_p, log10_P_grid, log10_eps_grid)
    return 10.0 ** log_e


if __name__ == "__main__":
    from src.units import geom_to_mev_fm3

    print("=== Comparing PchipInterpolator vs. CubicSpline on All 4 EoS Tables ===")
    for name in EOS_NAMES:
        eos_pchip = load_eos(name, method="pchip")
        eos_cubic = load_eos(name, method="cubic")


        log_e_mid = 0.5 * (np.log10(eos_pchip.eps_geom[:-1]) + np.log10(eos_pchip.eps_geom[1:]))
        eps_mid = 10.0 ** log_e_mid

        P_pchip = 10.0 ** eos_pchip.master_spline(log_e_mid)
        P_cubic = 10.0 ** eos_cubic.master_spline(log_e_mid)
        max_rel_P_diff = np.max(np.abs(P_pchip - P_cubic) / P_pchip)

        cs2_pchip = eos_pchip.sound_speed_sq(eps_mid)
        cs2_cubic = eos_cubic.sound_speed_sq(eps_mid)
        max_cs2_diff = np.max(np.abs(cs2_pchip - cs2_cubic))


        test_eps = eos_pchip.eps_geom[150]
        P_rt = interp_p_from_eps(test_eps, eos_pchip.log10_eps_grid, eos_pchip.log10_P_grid)
        eps_rt = interp_eps_from_p(
            P_rt, eos_pchip.log10_eps_grid, eos_pchip.log10_P_grid, eos_pchip.P_surface_min
        )
        rt_err = abs(eps_rt - test_eps) / test_eps

        if eos_pchip.eps_causal is None:
            causal_str = "causal throughout table"
        else:
            causal_str = (
                f"eps_causal = {geom_to_mev_fm3(eos_pchip.eps_causal):.1f} MeV fm^-3 "
                f"({eos_pchip.eps_causal:.4e} km^-2)"
            )

        print(f"\n[{name}]")
        print(f"  Table range     : P_min = {eos_pchip.P_surface_min:.3e} km^-2, "
              f"eps_max = {geom_to_mev_fm3(eos_pchip.eps_max):.1f} MeV fm^-3")
        print(f"  PCHIP vs Cubic  : max rel P diff = {max_rel_P_diff:.3e} | "
              f"max |Delta(c_s^2)| = {max_cs2_diff:.4f}")
        print(f"  Numba round-trip: rel err = {rt_err:.2e}")
        print(f"  Causality check : {causal_str}")
