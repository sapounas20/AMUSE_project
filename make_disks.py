import numpy as np
from amuse.lab import *
from amuse.ext.protodisk import ProtoPlanetaryDisk


# Initialize a population of protoplanetary disks around low-mass stars.
#
# - Select stars with masses below 2 solar masses (Msun).
# - Randomly assign disks to a fraction of these stars (default: 50%).
# - Set each disk's initial mass to 5% of its host star's mass.
# - Set the initial disk radius to 100 AU.
# - Store the host star's identity to track its disk during evolution.
#
# Each disk is represented by its mass and radius, rather than
# individual gas particles, to reduce computational cost.


import numpy as np

from amuse.lab import units
from amuse.community.vader.interface import Vader


# ============================================================
# 1. Initialize a population of disk-hosting AMUSE stars
# ============================================================

def initialize_disks(
    stars,
    fraction=0.5,
    disk_mass_fraction=0.05,
    radius_au=100.0,
    host_mass_limit=2.0,
    seed=123,
):
    """
    Select disk hosts from an AMUSE Particles set.

    Returns an AMUSE Particles subset with additional
    disk properties. VADER workers are created later,
    one at a time, to avoid excessive MPI processes.
    """

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")

    if disk_mass_fraction <= 0 or radius_au <= 0:
        raise ValueError("Disk mass and radius must be positive")

    # AMUSE stellar masses, expressed numerically in Msun
    stellar_masses = stars.mass.value_in(units.MSun)

    eligible = np.flatnonzero(
        stellar_masses < host_mass_limit
    )

    if len(eligible) == 0:
        raise ValueError("No eligible disk-hosting stars")

    rng = np.random.default_rng(seed)

    n_disks = max(1, int(round(fraction * len(eligible))))

    indices = np.sort(
        rng.choice(eligible, size=n_disks, replace=False)
    )

    # This remains an AMUSE Particles collection.
    hosts = stars[indices].copy()

    # Preserve original stellar indices for comparing Q runs.
    hosts.host_index = indices

    # AMUSE quantities, not dimensionless disk masses.
    hosts.initial_disk_mass = (
        disk_mass_fraction * hosts.mass
    )

    hosts.disk_mass = hosts.initial_disk_mass

    hosts.disk_radius = (
        np.full(n_disks, radius_au) | units.au
    )

    return hosts


# ============================================================
# 2. Calculate irradiation from AMUSE stellar snapshots
# ============================================================

def relative_uv_intensity(
    stars,
    disk_hosts,
    uv_mass_limit=8.0,
    minimum_separation_pc=0.001,
):
    """
    Calculate a dimensionless irradiation proxy.

    I = sum_j [(M_j / 8 Msun)^3.5 / (d_ij / 1 pc)^2]

    UV sources are stars with masses >= uv_mass_limit.

    IMPORTANT:
    This is NOT a calibrated FUV flux in G0 units.
    """

    # Select massive stars using AMUSE particle attributes.
    sources = stars[
        stars.mass >= (uv_mass_limit | units.MSun)
    ]

    if len(sources) == 0:
        return np.zeros(len(disk_hosts))

    # Identify hosts by their AMUSE particle keys.
    # This avoids relying on an unchanged particle order.
    key_to_index = {
        int(key): i
        for i, key in enumerate(np.asarray(stars.key))
    }

    host_indices = np.array([
        key_to_index[int(key)]
        for key in np.asarray(disk_hosts.key)
    ])

    # Positions are taken directly from the AMUSE snapshot.
    host_positions = np.column_stack([
        stars.x[host_indices].value_in(units.pc),
        stars.y[host_indices].value_in(units.pc),
        stars.z[host_indices].value_in(units.pc),
    ])

    source_positions = np.column_stack([
        sources.x.value_in(units.pc),
        sources.y.value_in(units.pc),
        sources.z.value_in(units.pc),
    ])

    differences = (
        host_positions[:, None, :]
        - source_positions[None, :, :]
    )

    distance_squared = np.sum(differences**2, axis=2)

    distance_squared = np.maximum(
        distance_squared,
        minimum_separation_pc**2
    )

    source_masses = sources.mass.value_in(units.MSun)

    weights = (source_masses / 8.0)**3.5

    return np.sum(
        weights[None, :] / distance_squared,
        axis=1
    )


def disk_host_fuv_flux_G0(
    stars,
    disk_hosts,
    minimum_separation=100 | units.au,
):
    """
    Physical external FUV flux (in G0) at each disk host.

    Uses the SeBa-based FUV luminosities stored as the `L_fuv`
    attribute on every snapshot by cluster_tools.evolve_cluster
    (blackbody 6-13.6 eV band, stars >= 8 Msun).

    F_i = sum_j L_fuv,j / (4 pi d_ij^2), with d_ij >= minimum_separation,
    divided by G0 = 1.6e-3 erg s^-1 cm^-2 (Habing field).

    Hosts are matched to snapshot stars by AMUSE particle key,
    so the result is ordered like `disk_hosts`.
    """
    from cluster_tools import G0

    if not hasattr(stars, "L_fuv"):
        raise ValueError(
            "Snapshot has no L_fuv attribute; produce snapshots with "
            "cluster_tools.evolve_cluster (Ph4 + SeBa)."
        )

    key_to_index = {
        int(key): i for i, key in enumerate(np.asarray(stars.key))
    }
    host_indices = np.array([
        key_to_index[int(key)] for key in np.asarray(disk_hosts.key)
    ])

    l_fuv_lsun = stars.L_fuv.value_in(units.LSun)
    source_indices = np.flatnonzero(l_fuv_lsun > 0)
    if len(source_indices) == 0:
        return np.zeros(len(disk_hosts))

    position_cm = np.column_stack([
        stars.x.value_in(units.cm),
        stars.y.value_in(units.cm),
        stars.z.value_in(units.cm),
    ])
    differences = (
        position_cm[host_indices][:, None, :]
        - position_cm[source_indices][None, :, :]
    )
    distance_squared = np.maximum(
        np.sum(differences**2, axis=2),
        minimum_separation.value_in(units.cm)**2,
    )

    l_fuv_erg_s = (
        stars.L_fuv[source_indices].value_in(units.erg / units.s)
    )
    flux_cgs = np.sum(
        l_fuv_erg_s[None, :] / (4 * np.pi * distance_squared),
        axis=1,
    )
    return flux_cgs / G0.value_in(units.erg / units.s / units.cm**2)


# ============================================================
# 3. Create a physical disk in AMUSE VADER
# ============================================================

def initialize_vader_disk(
    host_mass=1 | units.MSun,
    disk_mass=0.05 | units.MSun,
    n_cells=200,
    alpha=0.005,
    characteristic_radius=50 | units.au,
):
    """
    Initialize a VADER protoplanetary disk.

    The surface density is a smooth exponential taper.
    The thermal prescription is provisional.

    The caller must call vader.stop().
    """

    if n_cells < 10 or alpha <= 0:
        raise ValueError("Invalid grid size or viscosity")

    vader = Vader(mode="pedisk")

    try:
        vader.initialize_keplerian_grid(
            n_cells,
            False,                    # Logarithmic grid
            0.05 | units.au,
            2000 | units.au,
            host_mass
        )

        vader.parameters.alpha = alpha
        vader.parameters.initial_timestep = 0.01 | units.yr
        vader.parameters.mass_source_function = False

        # Boundary conditions. VADER's default (type 1 = fixed mass
        # flux, 0 g/s at both edges) is a closed box: gas spreads but
        # never accretes onto the star, so the disk mass stays exactly
        # constant. Use a zero-torque inner boundary (type 3) so gas
        # can flow onto the star; keep the outer edge closed, since
        # external photoevaporation is applied separately.
        vader.parameters.inner_pressure_boundary_type = 3
        vader.parameters.inner_pressure_boundary_torque = (
            0 | units.g * units.cm**2 / units.s**2
        )

        r_au = vader.grid.r.value_in(units.au)
        area = vader.grid.area.value_in(units.au**2)

        Rc = characteristic_radius.value_in(units.au)

        # Smooth initial surface-density distribution
        profile = np.exp(-r_au / Rc) / r_au

        floor = (
            1e-12 | (units.g / units.cm**2)
        ).value_in(units.MSun / units.au**2)

        target_mass = disk_mass.value_in(units.MSun)
        floor_mass = floor * np.sum(area)

        if target_mass <= floor_mass:
            raise ValueError("Disk mass is below the grid floor")

        sigma = floor + (
            (target_mass - floor_mass)
            * profile / np.sum(profile * area)
        )

        vader.grid.column_density = (
            sigma | (units.MSun / units.au**2)
        )

        # Provisional temperature model
        temperature = np.maximum(
            10.0,
            280.0 * r_au**(-0.5)
        )

        sigma_cgs = vader.grid.column_density.value_in(
            units.g / units.cm**2
        )

        k_B = 1.380649e-16
        m_H = 1.6735575e-24
        mu = 2.34

        pressure = (
            sigma_cgs * k_B * temperature / (mu * m_H)
        )

        gamma = float(vader.parameters.gamma)

        if gamma <= 1:
            raise ValueError("VADER gamma must exceed 1")

        vader.grid.pressure = (
            pressure | (units.g / units.s**2)
        )

        vader.grid.internal_energy = (
            pressure / (gamma - 1)
        ) | (units.g / units.s**2)

        return vader

    except Exception:
        try:
            vader.stop()
        except Exception:
            pass
        raise


# ============================================================
# 4. Measure disk properties from VADER
# ============================================================

def disk_mass_msun(vader):
    """Total disk gas mass in solar masses."""

    mass = (
        vader.grid.column_density * vader.grid.area
    ).sum()

    return mass.value_in(units.MSun)


def disk_radius_90(vader):
    """
    Approximate radius enclosing 90% of the disk mass.

    This is an enclosed-mass radius, not the physical
    photoevaporative outer edge.
    """

    radii = vader.grid.r.value_in(units.au)

    cell_masses = (
        vader.grid.column_density * vader.grid.area
    ).value_in(units.MSun)

    cumulative_mass = np.cumsum(cell_masses)

    return np.interp(
        0.9 * cumulative_mass[-1],
        cumulative_mass,
        radii
    )


# ============================================================
# 5. Apply external gas removal to the VADER grid
# ============================================================

def remove_outer_disk_mass(
    vader,
    mass_loss,
    radius_cut_au=100.0,
):
    """
    Remove a requested AMUSE mass quantity from outer cells.

    The mass sink is a prototype, not a calibrated
    external photoevaporation model.

    Returns the actual mass removed as an AMUSE quantity.
    """

    requested = mass_loss.value_in(units.MSun)

    if requested < 0:
        raise ValueError("Mass loss cannot be negative")

    if requested == 0:
        return 0 | units.MSun

    r = vader.grid.r.value_in(units.au)
    area = vader.grid.area.value_in(units.au**2)

    sigma = vader.grid.column_density.value_in(
        units.MSun / units.au**2
    ).copy()

    pressure = vader.grid.pressure.value_in(
        units.g / units.s**2
    ).copy()

    energy = vader.grid.internal_energy.value_in(
        units.g / units.s**2
    ).copy()

    floor = (
        1e-12 | (units.g / units.cm**2)
    ).value_in(units.MSun / units.au**2)

    removable = np.where(
        r >= radius_cut_au,
        np.maximum(sigma - floor, 0),
        0.0
    )

    available_mass = np.sum(removable * area)

    if available_mass <= 0:
        return 0 | units.MSun

    actual_loss = min(requested, available_mass)

    fraction = actual_loss / available_mass

    sigma_new = sigma - fraction * removable

    ratio = np.divide(
        sigma_new,
        sigma,
        out=np.ones_like(sigma),
        where=sigma > 0
    )

    # Update all three VADER grid variables.
    vader.grid.column_density = (
        sigma_new | (units.MSun / units.au**2)
    )

    vader.grid.pressure = (
        pressure * ratio
    ) | (units.g / units.s**2)

    vader.grid.internal_energy = (
        energy * ratio
    ) | (units.g / units.s**2)

    return actual_loss | units.MSun





def evolve_vader_in_chunks(
    vader,
    target_time,
    max_chunk_yr=1000.0,
):
    """
    Advance an AMUSE VADER disk to an absolute target time.

    Uses shorter external intervals for diagnostics.
    VADER still handles all viscous evolution internally.

    Raises an informative exception if evolution fails.
    """

    target_yr = target_time.value_in(units.yr)

    while True:
        current_yr = vader.model_time.value_in(units.yr)

        if current_yr >= target_yr - 1e-9:
            break

        next_yr = min(
            current_yr + max_chunk_yr,
            target_yr
        )

        try:
            vader.evolve_model(next_yr | units.yr)

        except Exception as exc:
            sigma = vader.grid.column_density.value_in(
                units.g / units.cm**2
            )

            raise RuntimeError(
                f"VADER failed between "
                f"{current_yr:.2f} and {next_yr:.2f} yr; "
                f"finite densities={np.all(np.isfinite(sigma))}; "
                f"minimum density={np.min(sigma):.3e} g/cm²"
            ) from exc



# ============================================================
# 6. Evolve a disk population with AMUSE VADER
# ============================================================

def evolve_disk_population(
    snapshots,
    disk_hosts,
    reference_intensity=100.0,
    reference_wind_rate=1e-8,
    n_cells=200,
    alpha=0.005,
    max_hosts=None,
    irradiation="proxy",
):
    """
    Evolve disk hosts using AMUSE VADER.

    Ph4 snapshots provide stellar positions.
    The irradiation determines an illustrative
    wind rate between consecutive snapshots.

    irradiation selects what drives the wind:
      "proxy" - dimensionless mass-weighted proxy
                (relative_uv_intensity); reference_intensity
                is in the same dimensionless units.
      "G0"    - physical FUV flux in G0 from the SeBa
                luminosities (disk_host_fuv_flux_G0);
                reference_intensity is then in G0.

    reference_wind_rate is in Msun/year.

    max_hosts limits the run for testing.
    VADER workers are created and stopped sequentially.
    """

    if len(snapshots) < 2:
        raise ValueError("At least two snapshots are required")

    if reference_intensity <= 0 or reference_wind_rate < 0:
        raise ValueError("Invalid wind parameters")

    if max_hosts is not None:
        disk_hosts = disk_hosts[:max_hosts].copy()

    if len(disk_hosts) == 0:
        raise ValueError("No disk hosts selected")

    times = np.array([
        time.value_in(units.yr)
        for time, _ in snapshots
    ])

    if np.any(np.diff(times) <= 0):
        raise ValueError("Snapshot times must increase")

    # Precompute irradiation from the AMUSE snapshots.
    if irradiation == "proxy":
        irradiation_function = relative_uv_intensity
    elif irradiation == "G0":
        irradiation_function = disk_host_fuv_flux_G0
    else:
        raise ValueError('irradiation must be "proxy" or "G0"')

    intensities = np.array([
        irradiation_function(stars, disk_hosts)
        for _, stars in snapshots
    ])

    n_times = len(times)
    n_disks = len(disk_hosts)

    mass_history = np.zeros((n_times, n_disks))
    radius_history = np.zeros((n_times, n_disks))
    wind_history = np.zeros((n_times, n_disks))

    # Run one VADER worker per disk, sequentially.
    for i, host in enumerate(disk_hosts):

        vader = initialize_vader_disk(
            host_mass=host.mass,
            disk_mass=host.initial_disk_mass,
            n_cells=n_cells,
            alpha=alpha,
            characteristic_radius=host.disk_radius / 2
        )

        try:
            mass_history[0, i] = disk_mass_msun(vader)
            radius_history[0, i] = disk_radius_90(vader)

            for k in range(1, n_times):

                dt_yr = times[k] - times[k - 1]

                # VADER takes an absolute model time.
                target_time = (
                    times[k] - times[0]
                ) | units.yr

                # 1. Viscous evolution in AMUSE VADER.
                
                try:
                    evolve_vader_in_chunks(
                        vader,
                        target_time,
                        max_chunk_yr=1000.0
                    )

                except Exception:
                    print(
                        f"Failed disk host: {i}, "
                        f"key={host.key}, "
                        f"M_star={host.mass.value_in(units.MSun):.3f} Msun, "
                        f"snapshot={k}, "
                        f"target={target_time.value_in(units.yr):.1f} yr"
                    )
                    raise

                # 2. Approximate UV intensity over the interval.
                mean_intensity = 0.5 * (
                    intensities[k - 1, i]
                    + intensities[k, i]
                )

                # Prototype irradiation-dependent wind.
                wind_rate = (
                    reference_wind_rate
                    * np.sqrt(mean_intensity / reference_intensity)
                )

                requested_loss = (
                    wind_rate * dt_yr
                ) | units.MSun

                # 3. External gas removal from VADER.
                removed = remove_outer_disk_mass(
                    vader,
                    requested_loss,
                    radius_cut_au=host.disk_radius.value_in(
                        units.au
                    )
                )

                wind_history[k, i] = (
                    wind_history[k - 1, i]
                    + removed.value_in(units.MSun)
                )

                # 4. Read properties directly from VADER.
                mass_history[k, i] = disk_mass_msun(vader)
                radius_history[k, i] = disk_radius_90(vader)

                if not np.isfinite(mass_history[k, i]):
                    raise RuntimeError(
                        f"Non-finite disk mass for host {host.key}"
                    )

        finally:
            vader.stop()

    initial_mass = disk_hosts.initial_disk_mass.value_in(
        units.MSun
    )

    return {
        "times_yr": times,
        "host_keys": np.asarray(disk_hosts.key).copy(),
        "host_indices": np.asarray(disk_hosts.host_index).copy(),
        "mass_msun": mass_history,
        "radius_au": radius_history,
        "wind_loss_msun": wind_history,
        "remaining_fraction": mass_history / initial_mass[None, :],
        "relative_uv_intensity": intensities,
        "irradiation": irradiation,
        "initial_mass_msun": initial_mass,
    }






# Calculate the relative UV radiation received by each disk.
#
# - Identify massive stars (M >= 8 Msun) as UV radiation sources.
# - Calculate the 3D distance between each disk host and UV source.
# - Estimate radiation exposure using the inverse-square law:
#       I = sum[(M_uv / 8 Msun)^3.5 / d^2]
#   where d is measured in parsecs.
# - More massive stars contribute more strongly to the exposure.
# - Nearby UV sources have a greater effect than distant ones.
# - Apply a minimum separation to avoid numerical divergence.
#
# This is a dimensionless, mass-weighted UV exposure proxy,
# not a physically calibrated FUV flux.


#def relative_uv_intensity(stars, host_indices, uv_mass_limit=8.0,
                          #luminosity_exponent=3.5,
                          #minimum_separation_pc=0.001):
    """Dimensionless mass-weighted inverse-square UV *proxy*, NOT FUV flux.

    I_i = sum_j (M_j/8 Msun)**alpha * (1 pc/d_ij)**2,
    over source stars with M_j >= 8 Msun. The power-law is illustrative.
    """
    masses = np.asarray(stars.mass.value_in(units.MSun), dtype=float)
    source_indices = np.flatnonzero(masses >= uv_mass_limit)
    if len(source_indices) == 0:
        return np.zeros(len(host_indices), dtype=float)

    coords = np.column_stack((
        stars.x.value_in(units.pc),
        stars.y.value_in(units.pc),
        stars.z.value_in(units.pc),
    ))
    host_pos = coords[host_indices]
    source_pos = coords[source_indices]
    d2_pc2 = np.sum((host_pos[:, None, :] - source_pos[None, :, :])**2,
                    axis=2)
    d2_pc2 = np.maximum(d2_pc2, minimum_separation_pc**2)

    weights = (masses[source_indices] / 8.0) ** luminosity_exponent
    return np.sum(weights[None, :] / d2_pc2, axis=1)

# Simulate the gradual evaporation of protoplanetary disks.
#
# - Use snapshots from the Ph4 gravitational simulation.
# - Track each disk as its host star moves through the cluster.
# - Calculate the UV exposure received at each snapshot.
# - Reduce disk mass according to the approximate mass-loss law:
#       dM/dt = -(M / tau) * sqrt(I / I_ref)
#   where:
#       M     = current disk mass
#       tau   = characteristic erosion timescale
#       I     = relative UV exposure
#       I_ref = reference exposure
# - Estimate mass loss between consecutive snapshots using
#   the average exposure-dependent erosion rate.
# - Update the disk radius as mass decreases:
#       R = R_initial * (M / M_initial)^0.5
# - Prevent disk masses from becoming negative.
#
# Returns the evolution of disk masses, radii, remaining
# mass fractions, and UV exposure over time.
#
# NOTE: This is a simplified photoevaporation model.
# Physical mass-loss prescriptions and viscous disk evolution
# (e.g. using FRIED and VADER) are not yet implemented.


#def evolve_disk_population(snapshots, disks, reference_intensity=100.0,
                           #erosion_timescale_myr=1.0, radius_exponent=0.5):
    """Evolve scalar disk masses using an explicitly *toy* erosion law.

    dM/dt = -M/tau * sqrt(I / I_ref).
    Between snapshots, a trapezoidal average of sqrt(I/I_ref) is used.
    This has a positive analytic solution; no disk can acquire negative mass.
    Radii vary as R/R0=(M/M0)**radius_exponent (heuristic only).
    """
    if reference_intensity <= 0 or erosion_timescale_myr <= 0:
        raise ValueError("Reference intensity and timescale must be positive")
    if radius_exponent < 0:
        raise ValueError("radius_exponent must be non-negative")
    if len(snapshots) == 0:
        raise ValueError("No snapshots were supplied")

    indices = disks["host_indices"]
    masses0 = disks["initial_mass_msun"]
    radii0 = disks["initial_radius_au"]
    times = np.asarray([t.value_in(units.Myr) for t, _ in snapshots],
                       dtype=float)
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("Snapshot times must be strictly increasing")

    intensities = []
    for _, stars in snapshots:
        if len(stars) != disks["n_stars"] or not np.array_equal(
                np.asarray(stars.key)[indices], disks["host_keys"]):
            raise ValueError("Snapshot star order/keys changed: host mapping unsafe")
        intensities.append(relative_uv_intensity(stars, indices))
    intensities = np.asarray(intensities)

    # The integral of 1/tau_eff determines the remaining mass fraction.
    rate = np.sqrt(intensities / reference_intensity) / erosion_timescale_myr
    cumulative = np.zeros(len(indices), dtype=float)
    mass_history = [masses0.copy()]
    for k in range(1, len(times)):
        dt = times[k] - times[k-1]
        cumulative += dt * (rate[k-1] + rate[k]) / 2.0
        mass_history.append(masses0 * np.exp(-cumulative))

    mass_history = np.asarray(mass_history)
    remaining = mass_history / masses0[None, :]
    radius_history = radii0[None, :] * remaining**radius_exponent

    return {
        "times_myr": times,
        "mass_msun": mass_history,
        "radius_au": radius_history,
        "remaining_fraction": remaining,
        "relative_uv_intensity": intensities,
        "host_indices": indices,
        "host_keys": disks["host_keys"],
        "initial_mass_msun": masses0,
    }



#def initial_vader_profile(disk_mass_msun, disk_radius_au,
                          #n_cells=100, r_min=0.05, r_max=2000.0):
    """
    Construct a radial surface-density profile for VADER.

    Returns cell edges in AU and cell-averaged surface density
    in Msun/AU^2. The total initial mass is normalized exactly.
    """

    if disk_mass_msun <= 0:
        raise ValueError("Disk mass must be positive")
    if not r_min < disk_radius_au < r_max:
        raise ValueError("Disk radius must lie inside the grid")

    edges = np.geomspace(r_min, r_max, n_cells + 1)
    rc = disk_radius_au

    # Initial disk extends only to disk_radius_au.
    inner = edges[:-1]
    outer = np.minimum(edges[1:], disk_radius_au)

    weights = np.zeros(n_cells)
    valid = outer > inner

    weights[valid] = (
        np.exp(-inner[valid] / rc)
        - np.exp(-outer[valid] / rc)
    )

    cell_masses = disk_mass_msun * weights / weights.sum()

    cell_areas = np.pi * (edges[1:]**2 - edges[:-1]**2)
    sigma = cell_masses / cell_areas

    return edges, sigma




### Max's Add_Disk Function that is Not Used with Adonis's Code- 

# Generate particle-based protoplanetary disks using AMUSE.
#
# - Select a fraction of stars with M < 2 Msun.
# - Create a disk of gas particles around each selected star.
# - Assign disk mass and inner/outer radii.
# - Randomize disk orientation.
# - Translate disk positions and velocities to match the host star.
# - Store the host star's key for disk identification.
#
# Unlike the simplified disk-population model, this function
# creates individual particles representing the disk structure.
# It does not evolve the disks or calculate photoevaporation.

def add_disks(stars, fraction=0.5, n_disk=500,
              r_min=5 | units.au, r_max=100 | units.au, disk_mass=0.05):
    """Give a disk to `fraction` of the stars below 2 MSun. Returns the disk particles."""

    # Several clusters (a list, or your `clusters` dict) -> do each one
    if isinstance(stars, dict):
        return {name: add_disks(s, fraction, n_disk, r_min, r_max, disk_mass)
                for name, (s, conv) in stars.items()}
    # one cluster (but we dont use it) 
    if isinstance(stars, list):
        return [add_disks(s, fraction, n_disk, r_min, r_max, disk_mass) for s in stars]

    # Randomly pick which low-mass stars get a disk
    low_mass = stars[stars.mass < 2 | units.MSun]
    n_hosts = int(fraction * len(low_mass))
    hosts = low_mass.random_sample(n_hosts)

    all_disks = Particles()
    for star in hosts:
        converter = nbody_system.nbody_to_si(star.mass, r_min)
        disk = ProtoPlanetaryDisk(n_disk, convert_nbody=converter,
                                  Rmin=1.0, Rmax=r_max / r_min,
                                  discfraction=disk_mass).result

        # Random orientation, then move the disk onto its star
        disk.rotate(np.random.uniform(0, np.pi), np.random.uniform(0, 2 * np.pi), 0.0)
        disk.position += star.position
        disk.velocity += star.velocity
        disk.host_key = star.key       # remember which star owns the disk

        all_disks.add_particles(disk)

    return all_disks

