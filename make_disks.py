import numpy as np
from fried import fried_mdot
from amuse.units import units
from amuse.community.vader.interface import Vader

# Physical constants (cgs) and numerical floor for the disk models
K_B = 1.380649e-16          # Boltzmann constant, erg / K
M_H = 1.6735575e-24         # hydrogen mass, g
MU = 2.34                   # mean molecular weight of the disk gas

# Lower limit of density, introduce this to avoid the rounding error, because we will use density in some disk quantity calculation
SIGMA_FLOOR = (1e-12 | units.g / units.cm**2).value_in(units.MSun / units.au**2)


# ============================================================
# 1. Initialize a population of disk-hosting AMUSE stars
# ============================================================


def initialize_disks(stars, disk_mass_fraction=0.05,
                     disk_radius=100 | units.au,
                     host_mass_limit=2 | units.MSun):

    hosts = stars[stars.mass < host_mass_limit].copy()
    #save a copy of these stars to pair hosts across Q runs
    hosts.host_index = np.arange(len(hosts))
    hosts.initial_disk_mass = disk_mass_fraction * hosts.mass
    
    # Disk radius scales with stellar mass: R_d = disk_radius * (M* / MSun)^0.5
    hosts.disk_radius = disk_radius * hosts.mass.value_in(units.MSun)**0.5

    return hosts


# ============================================================
# 3. Create disk in AMUSE VADER
# ============================================================

def initialize_vader_disk(m_star, disk_mass, r_c, alpha=5e-3, n_cells=150,
                          r_min=0.5 | units.au, r_max=2000 | units.au):
   
    # Use basic disk model
    vader = Vader(redirection="none")
    try:
        # Logarithmic grid of n_cells rings between r_min and r_max (True -> Linear spacing; False -> log spacing)
        # using keplerian_frid here because we need to know the rotation speed for every grid
        vader.initialize_keplerian_grid(n_cells, False, r_min, r_max, m_star)

        # viscous parameter
        vader.parameters.alpha = alpha


        # The outer boundary stays closed; we will delete the mass manually.
        vader.parameters.inner_pressure_boundary_type = 3
        vader.parameters.inner_pressure_boundary_torque = 0 | units.g * units.cm**2 / units.s**2

        r = vader.grid.r.value_in(units.au) # ring radius
        area = vader.grid.area.value_in(units.au**2) # ring areas, au^2

        # Lynden-Bell & Pringle profile: exp(-r/r_c)/r, normalised so that sum(Sigma * area) = disk_mass
        profile = np.exp(-r / r_c.value_in(units.au)) / r
        sigma = disk_mass.value_in(units.MSun) * profile / np.sum(profile * area)
        sigma = np.maximum(sigma, SIGMA_FLOOR) # Sigma in MSun / au^2
        vader.grid.column_density = sigma | units.MSun / units.au**2

        # Provisional temperature profile: T = 280 K (r/au)^-1/2, at least 10 K
        T = np.maximum(280.0 * r**-0.5, 10.0)               # K

        # Vertically integrated pressure P = Sigma k_B T / (mu m_H), in cgs
        sigma_cgs = vader.grid.column_density.value_in(units.g / units.cm**2)
        pressure = sigma_cgs * K_B * T / (MU * M_H)         # g / s^2
        vader.grid.pressure = pressure | units.g / units.s**2


        return vader
    except Exception:
        vader.stop()
        raise


# ============================================================
# 4. Measure disk properties from VADER
# ============================================================

def disk_mass_msun(vader):
    """Total disk gas mass in solar masses."""

    mass = (vader.grid.column_density * vader.grid.area).sum()

    return mass.value_in(units.MSun)


def disk_radius_90(vader):
    """
    Approximate radius enclosing 90% of the disk mass.

    This is an enclosed-mass radius, not the physical
    photoevaporative outer edge.
    """

    radii = vader.grid.r.value_in(units.au)

    cell_masses = (vader.grid.column_density * vader.grid.area).value_in(units.MSun)

    cumulative_mass = np.cumsum(cell_masses)

    return np.interp(0.9 * cumulative_mass[-1],cumulative_mass,radii)

def accreted_mass_msun(vader):
    """Cumulative mass that has flowed through the inner boundary onto the star, in MSun."""
    # inner_boundary_mass_out is positive for mass entering the grid,
    # so mass flowing onto the star is its negative
    return -vader.inner_boundary_mass_out.value_in(units.MSun)


# ============================================================
# 5. Apply external gas removal to the VADER grid
# ============================================================

def remove_outer_mass(vader, mass_loss, r_edge, edge_fraction=0.9):
    """Remove mass_loss from the rings at r >= edge_fraction * r_edge.
    All these rings are scaled by one common factor, never below SIGMA_FLOOR.
    Pressure and internal energy are scaled by the same factor, so the
    temperature of each ring is unchanged. Returns the mass actually removed.

    define the edge radius -> remove the outer mass from there"""
    r = vader.grid.r.value_in(units.au)
    area = vader.grid.area.value_in(units.au**2)
    # area density
    sigma = vader.grid.column_density.value_in(units.MSun / units.au**2)

    # Mass that can be taken from each outer ring
    # define the outer part (r > 90% r_edge)
    outer = r >= edge_fraction * r_edge.value_in(units.au)

    # clip is introduced to avoid negative value
    # 'removable' is density, 'avaliable' is mass
    removable = np.where(outer, sigma - SIGMA_FLOOR, 0.0).clip(min=0.0)
    available = np.sum(removable * area)

    dm = min(mass_loss.value_in(units.MSun), available)
    if dm <= 0:
        return 0 | units.MSun

    # Take the same fraction dm / available of the removable mass from every outer ring
    sigma_new = sigma - removable * dm / available
    ratio = sigma_new / sigma

    vader.grid.column_density = sigma_new | units.MSun / units.au**2
    vader.grid.pressure = vader.grid.pressure * ratio
    vader.grid.internal_energy = vader.grid.internal_energy * ratio
    return dm | units.MSun

def find_outer_edge(grid, vader, m_star, flux):
    """Locate the photoevaporating edge following Sellek et al. (2020):
    treat every ring as a possible disk edge, look up its FRIED mass-loss rate,
    and take the ring where that rate is largest.
    flux is in G0. Returns (r_edge, Mdot) as AMUSE quantities."""
    r = vader.grid.r.value_in(units.au)
    sigma = vader.grid.column_density.value_in(units.g / units.cm**2)

    # Rings below the FRIED grid get Mdot scaled with Sigma (see fried_mdot),
    # so nearly empty rings far outside the disk can never be chosen as the edge
    mdot = fried_mdot(grid, m_star.value_in(units.MSun), r, sigma, flux)
    i = np.argmax(mdot)
    return r[i] | units.au, mdot[i] | units.MSun / units.yr


# A test for single disk

def evolve_single_disk(grid, m_star, disk_mass, r_c, times, flux,
                       alpha=5e-3, dt_max=1e4 | units.yr, dt_min=10 | units.yr,
                       m_dispersed=0.03 | units.MEarth, edge_fraction=0.9):
    """Evolve one VADER disk under a time-dependent external FUV flux.

    grid  : FRIED grid from fried.load_fried
    times : snapshot times (AMUSE quantity array, starting at 0)
    flux  : FUV flux in G0 at those times (plain array, same length as times)

    Every step: find the photoevaporating edge with FRIED, remove Mdot * dt from
    the outer rings, then let VADER evolve viscously for dt. The step is at most
    dt_max and removes at most half of the outer-region mass.
    Returns a dict of plain arrays sampled at the snapshot times
    (mass, accreted and wind mass in MSun, radii in au, Mdot in MSun/yr)
    and the dispersal time in Myr (nan if the disk survives).
    """

    # use years as units for interpolation
    t_snap = times.value_in(units.yr)
    n_snap = len(t_snap)
    history = {name: np.zeros(n_snap)
               for name in ("mass", "r90", "r_edge", "mdot_ext", "m_acc", "m_wind")}

    # m_wind is a accumulator to store the mass which flowed away
    m_wind = 0 | units.MSun
    # the time disk disspear
    t_dispersal = np.nan


    vader = initialize_vader_disk(m_star, disk_mass, r_c, alpha=alpha)
    try:
        for k in range(n_snap):

            # 1. Advance the disk to the k-th snapshot time in small steps
            while t_snap[k] - vader.model_time.value_in(units.yr) > 1e-3:
                t_now = vader.model_time
                F = np.interp(t_now.value_in(units.yr), t_snap, flux)    # flux at this moment
                r_edge, mdot = find_outer_edge(grid, vader, m_star, F)

                # Time step: at most dt_max, at most half of the outer-region mass,
                # and never beyond the next snapshot
                dt = dt_max
                if mdot > (0 | units.MSun / units.yr):
                    outer = vader.grid.r >= edge_fraction * r_edge
                    m_outer = (vader.grid.column_density[outer] * vader.grid.area[outer]).sum()
                    dt = min(dt, max(0.5 * m_outer / mdot, dt_min))
                dt = min(dt, (t_snap[k] | units.yr) - t_now)

                # External photoevaporation, then viscous evolution
                m_wind += remove_outer_mass(vader, mdot * dt, r_edge, edge_fraction)
                vader.evolve_model(t_now + dt)

                if disk_mass_msun(vader) < m_dispersed.value_in(units.MSun):
                    break

            # 2. Record the disk state at this snapshot
            r_edge, mdot = find_outer_edge(grid, vader, m_star, flux[k])
            history["mass"][k] = disk_mass_msun(vader)
            history["r90"][k] = disk_radius_90(vader)
            history["r_edge"][k] = r_edge.value_in(units.au)
            history["mdot_ext"][k] = mdot.value_in(units.MSun / units.yr)
            history["m_acc"][k] = accreted_mass_msun(vader)
            history["m_wind"][k] = m_wind.value_in(units.MSun)

            # 3. Stop once the disk is dispersed; later snapshots keep mass = 0
            if history["mass"][k] < m_dispersed.value_in(units.MSun):
                t_dispersal = vader.model_time.value_in(units.Myr)
                history["m_acc"][k + 1:] = history["m_acc"][k]
                history["m_wind"][k + 1:] = history["m_wind"][k]
                break

    except Exception:
        print(f"Disk evolution failed at t = {vader.model_time.value_in(units.yr):.1f} yr")
        raise
    finally:
        vader.stop()

    history["t_dispersal"] = t_dispersal
    return history



# ============================================================
# 6. Evolve a disk population with AMUSE VADER
# ============================================================

def evolve_disk_population(grid, disk_hosts, times_myr, keys, flux,
                           alpha=5e-3, max_hosts=None, **kwargs):
    """Evolve the disks of all hosts in disk_hosts with evolve_single_disk.

    grid                  : FRIED grid from fried.load_fried
    disk_hosts            : output of initialize_disks
    times_myr, keys, flux : the F(t) table of the SAME cluster run, as returned by
                            cluster_tools.flux_history (or loaded from its npz file);
                            flux has shape (n_snap, n_hosts_in_table), in G0
    max_hosts             : evolve only the first max_hosts disks (for quick tests)
    kwargs                : passed on to evolve_single_disk (e.g. dt_max, m_dispersed)

    Each disk is matched to its column of the flux table by the host's particle key.
    Returns a dict with arrays of shape (n_snap, n_disk) for the disk history,
    plus the dispersal time and identifiers of every disk.
    """
    if max_hosts is not None:
        disk_hosts = disk_hosts[:max_hosts]

    # Column of the flux table that belongs to each disk host
    column = {int(k): i for i, k in enumerate(keys)}
    flux_hosts = flux[:, [column[int(k)] for k in disk_hosts.key]]

    # set the table for saving results
    times = times_myr | units.Myr
    n_snap, n_disk = len(times_myr), len(disk_hosts)
    names = ("mass", "r90", "r_edge", "mdot_ext", "m_acc", "m_wind")
    result = {name: np.zeros((n_snap, n_disk)) for name in names}
    result["t_dispersal"] = np.full(n_disk, np.nan)

    # envolve every disk
    for i, host in enumerate(disk_hosts):
        print(f"Evolving disk {i + 1}/{n_disk}", end="\r")
        history = evolve_single_disk(grid, host.mass, host.initial_disk_mass,
                                     host.disk_radius / 2, times, flux_hosts[:, i],
                                     alpha=alpha, **kwargs)
        for name in names:
            result[name][:, i] = history[name]
        result["t_dispersal"][i] = history["t_dispersal"]
    print()

    # Identifiers and inputs, so the result can be analysed on its own
    result["times_myr"] = np.asarray(times_myr)
    result["keys"] = np.asarray(disk_hosts.key)
    result["host_index"] = np.asarray(disk_hosts.host_index)
    result["initial_mass_msun"] = disk_hosts.initial_disk_mass.value_in(units.MSun)
    result["flux_G0"] = flux_hosts
    return result

