import numpy as np
from amuse.units import units
from cluster_tools import G0

# Conversion from surface density to FUV optical depth
M_H = 1.6735575e-24          # hydrogen mass, g
MU_H = 1.4                   # gas mass per hydrogen atom, in units of m_H (includes helium)
NH_PER_AV = 1.9e21           # N_H / A_V for Milky Way dust, cm^-2 mag^-1
TAU_PER_AV = 1.8             # tau_FUV / A_V, as commonly used in PDR models
SIGMA_TO_CGS = (1 | units.MSun / units.pc**2).value_in(units.g / units.cm**2)

def plummer_column(source_pos, host_pos, m_gas, a):
    """Gas surface density between one source and many hosts, through a Plummer sphere at the origin.

    source_pos : (3,) position of the radiating star, in pc
    host_pos   : (N, 3) positions of the disk hosts, in pc
    m_gas      : total gas mass, in MSun
    a          : Plummer scale radius, in pc
    Returns the surface density along each source-host segment, in MSun / pc^2.
    """
    d = host_pos - source_pos                      # (N, 3) segment from source to each host
    length = np.linalg.norm(d, axis=1)             # (N,) segment lengths
    e = d / length[:, None]                        # (N, 3) unit vectors along the segments

    # Coordinates along each line, measured from the point closest to the gas centre
    u1 = e @ source_pos                            # source end
    u2 = u1 + length                               # host end
    b2 = source_pos @ source_pos - u1**2           # squared closest distance to the centre
    
    A2 = a**2 + b2
    # Antiderivative of (A^2 + u^2)^(-5/2)
    def F(u):
        return u * (2 * u**2 + 3 * A2) / (3 * A2**2 * (A2 + u**2)**1.5)

    return 3 * m_gas * a**2 / (4 * np.pi) * (F(u2) - F(u1))

def gas_mass(t_myr, m_gas0, tau_gas):
    """Gas mass at time t_myr (Myr), decaying exponentially from m_gas0 with timescale tau_gas (Myr).
    tau_gas = np.inf keeps the gas forever."""
    return m_gas0 * np.exp(-t_myr / tau_gas)

def fuv_optical_depth(sigma):
    """FUV optical depth for a gas surface density sigma in MSun / pc^2 (plain number or array)."""
    n_h = sigma * SIGMA_TO_CGS / (MU_H * M_H)       # hydrogen column density, cm^-2
    a_v = n_h / NH_PER_AV                           # visual extinction, mag
    return TAU_PER_AV * a_v

def fuv_flux_extincted_G0(stars, m_gas, a, *, host_mass_limit=2 | units.MSun, d_min=100 | units.au):
    """Like cluster_tools.fuv_flux_G0, but each source's flux is attenuated by exp(-tau_FUV)
    through a Plummer gas sphere at the origin.

    m_gas : current gas mass, in MSun
    a     : Plummer scale radius of the gas, in pc
    Returns the FUV flux at each host (stars below host_mass_limit), in G0.
    """
    hosts = stars[stars.mass < host_mass_limit]
    sources = stars[stars.L_fuv > (0 | units.LSun)]
    host_pos = hosts.position.value_in(units.pc)          # plain (N, 3) array for plummer_column

    flux = np.zeros(len(hosts)) | units.erg / units.s / units.cm**2
    for s in sources:
        d = (hosts.position - s.position).lengths()
        d[d < d_min] = d_min
        sigma = plummer_column(s.position.value_in(units.pc), host_pos, m_gas, a)
        flux += s.L_fuv / (4 * np.pi * d**2) * np.exp(-fuv_optical_depth(sigma))

    return flux.value_in(G0)

def flux_history_extincted(history, m_gas0, a, tau_gas, host_mass_limit=2 | units.MSun):
    """Like cluster_tools.flux_history, but with gas extinction from a Plummer sphere
    whose mass decays as m_gas0 * exp(-t / tau_gas).

    history : list of (time, Particles) snapshots from evolve_cluster
    m_gas0  : initial gas mass, in MSun
    a       : Plummer scale radius of the gas, in pc
    tau_gas : gas removal timescale, in Myr (np.inf: gas never removed)
    Returns (times in Myr, host keys, host masses in MSun, F with shape (n_snap, n_host) in G0),
    in the same format as cluster_tools.flux_history.
    """
    t0, snap0 = history[0]
    hosts0 = snap0[snap0.mass < host_mass_limit]
    keys = hosts0.key
    m_star = hosts0.mass.value_in(units.MSun)

    times = []
    F_all = []
    for t, snapshot in history:
        # the hosts must be the same stars, in the same order, in every snapshot
        hosts = snapshot[snapshot.mass < host_mass_limit]
        if not np.array_equal(hosts.key, keys):
            raise ValueError(f"t = {t}, hosts are not same as initial")

        t_myr = t.value_in(units.Myr)
        m_gas = gas_mass(t_myr, m_gas0, tau_gas)
        times.append(t_myr)
        F_all.append(fuv_flux_extincted_G0(snapshot, m_gas, a, host_mass_limit=host_mass_limit))

    return np.array(times), keys, m_star, np.array(F_all)