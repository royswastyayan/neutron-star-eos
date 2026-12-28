import numpy as np
from numba import njit
from src.units import R_G_KM, geom_mass_to_msun
from src.eos import interp_eps_from_p, interp_p_from_eps

@njit
def polytrope_p_from_eps(eps, K=100.0, gamma=2.0):

    return K * (eps ** gamma)


@njit
def polytrope_eps_from_p(P, K=100.0, gamma=2.0):

    if P <= 0.0:
        return 0.0
    return (P / K) ** (1.0 / gamma)


@njit
def rhs_polytrope(r, m, P, K=100.0, gamma=2.0, relativistic=True):

    if P <= 0.0:
        return 0.0, 0.0

    eps = polytrope_eps_from_p(P, K, gamma)
    dm_dr = 4.0 * np.pi * (r ** 2) * eps

    if relativistic:
        dP_dr = -((eps + P) * (m + 4.0 * np.pi * (r ** 3) * P)) / (r * (r - 2.0 * m))
    else:
        dP_dr = -(m * eps) / (r ** 2)

    return dm_dr, dP_dr


@njit
def solve_polytrope_fast(
    eps_c,
    K=100.0,
    gamma=2.0,
    relativistic=True,
    step_frac=0.01,
    dr_min=1e-4,
    dr_max=0.05,
    r0=1e-5,
    r_max=50.0,
):

    r = r0
    P_c = polytrope_p_from_eps(eps_c, K, gamma)
    P = P_c
    m = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    P_stop = 1e-10 * P_c

    while P > P_stop and r < r_max:
        k1_m, k1_P = rhs_polytrope(r, m, P, K, gamma, relativistic)

        if abs(k1_P) > 0.0:
            dr_scale = step_frac * (P / abs(k1_P))
        else:
            dr_scale = dr_max

        near_center_cap = max(0.5 * r, dr_min)
        dr = min(dr_scale, min(dr_max, near_center_cap))
        dr = max(dr, dr_min)

        k2_m, k2_P = rhs_polytrope(
            r + 0.5 * dr, m + 0.5 * dr * k1_m, P + 0.5 * dr * k1_P, K, gamma, relativistic
        )
        k3_m, k3_P = rhs_polytrope(
            r + 0.5 * dr, m + 0.5 * dr * k2_m, P + 0.5 * dr * k2_P, K, gamma, relativistic
        )
        k4_m, k4_P = rhs_polytrope(
            r + dr, m + dr * k3_m, P + dr * k3_P, K, gamma, relativistic
        )

        r_next = r + dr
        m_next = m + (dr / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        P_next = P + (dr / 6.0) * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)

        if P_next <= P_stop:
            alpha = (P - P_stop) / (P - P_next)
            R = r + alpha * (r_next - r)
            M_geom = m + alpha * (m_next - m)
            return R, M_geom / R_G_KM

        r, m, P = r_next, m_next, P_next

    return np.nan, np.nan


@njit
def sweep_polytrope_fast(eps_c_grid, K=100.0, gamma=2.0, relativistic=True):

    n = eps_c_grid.shape[0]
    radii = np.empty(n, dtype=np.float64)
    masses = np.empty(n, dtype=np.float64)
    for i in range(n):
        R, M = solve_polytrope_fast(eps_c_grid[i], K, gamma, relativistic)
        radii[i] = R
        masses[i] = M
    return radii, masses


def solve_polytrope(
    eps_c,
    K=100.0,
    gamma=2.0,
    relativistic=True,
    step_frac=0.01,
    dr_min=1e-4,
    dr_max=0.05,
    r0=1e-5,
    r_max=50.0,
):

    r = r0
    P_c = float(polytrope_p_from_eps(eps_c, K, gamma))
    P = P_c
    m = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    P_stop = 1e-10 * P_c

    r_hist = [r]
    m_hist = [m]
    P_hist = [P]

    while P > P_stop and r < r_max:
        k1_m, k1_P = rhs_polytrope(r, m, P, K, gamma, relativistic)

        if abs(k1_P) > 0.0:
            dr_scale = step_frac * (P / abs(k1_P))
        else:
            dr_scale = dr_max

        near_center_cap = max(0.5 * r, dr_min)
        dr = min(dr_scale, min(dr_max, near_center_cap))
        dr = max(dr, dr_min)

        k2_m, k2_P = rhs_polytrope(
            r + 0.5 * dr, m + 0.5 * dr * k1_m, P + 0.5 * dr * k1_P, K, gamma, relativistic
        )
        k3_m, k3_P = rhs_polytrope(
            r + 0.5 * dr, m + 0.5 * dr * k2_m, P + 0.5 * dr * k2_P, K, gamma, relativistic
        )
        k4_m, k4_P = rhs_polytrope(
            r + dr, m + dr * k3_m, P + dr * k3_P, K, gamma, relativistic
        )

        r_next = r + dr
        m_next = m + (dr / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        P_next = P + (dr / 6.0) * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)

        if P_next <= P_stop:
            alpha = (P - P_stop) / (P - P_next)
            R = r + alpha * (r_next - r)
            M_geom = m + alpha * (m_next - m)
            r_hist.append(R)
            m_hist.append(M_geom)
            P_hist.append(P_stop)
            return (
                R,
                geom_mass_to_msun(M_geom),
                np.array(r_hist),
                np.array(m_hist),
                np.array(P_hist),
            )

        r, m, P = r_next, m_next, P_next
        r_hist.append(r)
        m_hist.append(m)
        P_hist.append(P)

    raise RuntimeError(f"Star did not reach surface before r_max={r_max} km.")

@njit
def rhs_tabulated(r, m, P, log10_eps_grid, log10_P_grid, P_surface_min):

    P_eff = P if P > P_surface_min else P_surface_min
    eps = interp_eps_from_p(P_eff, log10_eps_grid, log10_P_grid, P_surface_min)

    dm_dr = 4.0 * np.pi * (r ** 2) * eps
    dP_dr = -((eps + P_eff) * (m + 4.0 * np.pi * (r ** 3) * P_eff)) / (r * (r - 2.0 * m))
    return dm_dr, dP_dr


@njit
def solve_tabulated_fast(
    eps_c,
    log10_eps_grid,
    log10_P_grid,
    P_surface_min,
    step_frac=0.01,
    dr_min=1e-4,
    dr_max=0.05,
    r0=1e-5,
    r_max=50.0,
):

    r = r0
    P_c = interp_p_from_eps(eps_c, log10_eps_grid, log10_P_grid)
    P = P_c
    m = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    P_stop = 1e-10 * P_c
    if P_surface_min > P_stop:
        P_stop = P_surface_min

    while P > P_stop and r < r_max:
        k1_m, k1_P = rhs_tabulated(r, m, P, log10_eps_grid, log10_P_grid, P_surface_min)

        if abs(k1_P) > 0.0:
            dr_scale = step_frac * (P / abs(k1_P))
        else:
            dr_scale = dr_max

        near_center_cap = max(0.5 * r, dr_min)
        dr = min(dr_scale, min(dr_max, near_center_cap))
        dr = max(dr, dr_min)

        k2_m, k2_P = rhs_tabulated(
            r + 0.5 * dr,
            m + 0.5 * dr * k1_m,
            P + 0.5 * dr * k1_P,
            log10_eps_grid,
            log10_P_grid,
            P_surface_min,
        )
        k3_m, k3_P = rhs_tabulated(
            r + 0.5 * dr,
            m + 0.5 * dr * k2_m,
            P + 0.5 * dr * k2_P,
            log10_eps_grid,
            log10_P_grid,
            P_surface_min,
        )
        k4_m, k4_P = rhs_tabulated(
            r + dr,
            m + dr * k3_m,
            P + dr * k3_P,
            log10_eps_grid,
            log10_P_grid,
            P_surface_min,
        )

        r_next = r + dr
        m_next = m + (dr / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        P_next = P + (dr / 6.0) * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)

        if P_next <= P_stop:
            alpha = (P - P_stop) / (P - P_next)
            R = r + alpha * (r_next - r)
            M_geom = m + alpha * (m_next - m)
            return R, M_geom / R_G_KM

        r, m, P = r_next, m_next, P_next

    return np.nan, np.nan


@njit
def sweep_tabulated_fast(
    eps_c_grid,
    log10_eps_grid,
    log10_P_grid,
    P_surface_min,
    step_frac=0.01,
    dr_min=1e-4,
    dr_max=0.05,
    r0=1e-5,
    r_max=50.0,
):

    n = eps_c_grid.shape[0]
    radii = np.empty(n, dtype=np.float64)
    masses = np.empty(n, dtype=np.float64)
    for i in range(n):
        R, M = solve_tabulated_fast(
            eps_c_grid[i],
            log10_eps_grid,
            log10_P_grid,
            P_surface_min,
            step_frac,
            dr_min,
            dr_max,
            r0,
            r_max,
        )
        radii[i] = R
        masses[i] = M
    return radii, masses
