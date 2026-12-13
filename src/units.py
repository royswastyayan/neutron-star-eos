R_G_KM = 1.47662504               
MEV_FM3_TO_KM2 = 1.3237904e-6
MEV_FM3_TO_DYN_CM2 = 1.60218e33
MEV_FM3_TO_G_CM3 = 1.78266e12


def geom_mass_to_msun(m_geom_km):
    return m_geom_km / R_G_KM


def msun_to_geom_mass(m_msun):
    return m_msun * R_G_KM


def mev_fm3_to_geom(val_mev_fm3):
    return val_mev_fm3 * MEV_FM3_TO_KM2


def geom_to_mev_fm3(val_geom):
    return val_geom / MEV_FM3_TO_KM2


def mev_fm3_to_cgs_pressure(p_mev_fm3):
    return p_mev_fm3 * MEV_FM3_TO_DYN_CM2


def cgs_pressure_to_mev_fm3(p_cgs):
    return p_cgs / MEV_FM3_TO_DYN_CM2


def mev_fm3_to_cgs_density(eps_mev_fm3):
    return eps_mev_fm3 * MEV_FM3_TO_G_CM3


def cgs_density_to_mev_fm3(rho_cgs):
    return rho_cgs / MEV_FM3_TO_G_CM3


def cgs_pressure_to_geom(p_cgs):
    return mev_fm3_to_geom(cgs_pressure_to_mev_fm3(p_cgs))


def geom_to_cgs_pressure(p_geom):
    return mev_fm3_to_cgs_pressure(geom_to_mev_fm3(p_geom))


def cgs_density_to_geom(rho_cgs):
    return mev_fm3_to_geom(cgs_density_to_mev_fm3(rho_cgs))


def geom_to_cgs_density(eps_geom):
    return mev_fm3_to_cgs_density(geom_to_mev_fm3(eps_geom))


if __name__ == "__main__":
    import numpy as np

    test_val = 150.0
    assert np.isclose(geom_to_mev_fm3(mev_fm3_to_geom(test_val)), test_val, rtol=1e-14)
    assert np.isclose(cgs_pressure_to_mev_fm3(mev_fm3_to_cgs_pressure(test_val)), test_val, rtol=1e-14)
    assert np.isclose(cgs_density_to_mev_fm3(mev_fm3_to_cgs_density(test_val)), test_val, rtol=1e-14)
    assert np.isclose(geom_to_cgs_pressure(cgs_pressure_to_geom(1e35)), 1e35, rtol=1e-14)
    assert np.isclose(geom_to_cgs_density(cgs_density_to_geom(2.8e14)), 2.8e14, rtol=1e-14)
    assert np.isclose(geom_mass_to_msun(msun_to_geom_mass(1.4)), 1.4, rtol=1e-14)
    print("All unit round-trip tests passed.")