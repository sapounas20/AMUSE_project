from amuse.lab import *
from amuse.ic.fractalcluster import new_fractal_cluster_model
from amuse.ic.kroupa import new_kroupa_mass_distribution
from amuse.community.ph4.interface import Ph4
from amuse.community.seba.interface import SeBa
from amuse.units import nbody_system
from matplotlib import pyplot as plt
from scipy.integrate import quad
import numpy as np

### This .py file is a conglomerate of tools that we will use for our cluster evolution! 
### you can import them as follows- 
### from cluster_tools import *instert name of function* 
### this is helpful because it allows for our main notebook
### to be much less crowded & clear in what it is doing... 


def make_cluster(n_stars=1000, r_vir=1.0 | units.pc, fractal_dimension=1.6, seed=42,virial_ratio=0.5):
    
    # the definition and affects of fractal dimension?
    np.random.seed(seed)
    
    # 0.08 MSun is the minimum mass we consider because it's the Hydrogen-burning limit 
    # (otherwise they would be brown dwarfs) 
    masses = new_kroupa_mass_distribution(n_stars, mass_min=0.08 | units.MSun, mass_max=100 | units.MSun)
    converter = nbody_system.nbody_to_si(masses.sum(), r_vir)
    
    stars = new_fractal_cluster_model(
        n_stars, fractal_dimension=fractal_dimension,
        random_seed=seed, convert_nbody=converter)
    stars.mass = masses

    #reset the mass-center
    stars.move_to_center()
    #scale the position and velocity to guarantee the Virial_ratio=0.5
    stars.scale_to_standard(convert_nbody=converter, virial_ratio=virial_ratio)
    
    return stars, converter



#------------The FUV radiation (6-13.6eV) from star---------------

def fuv_fraction(T, *, E_FUV_LOW=6.0, E_FUV_HIGH = 13.6, K_B_EV = 8.617333e-5):
    if T <= 0:
        return 0.0
    x1 = E_FUV_LOW / (K_B_EV * T)
    x2 = E_FUV_HIGH / (K_B_EV * T)
    integral, _ = quad(lambda x: x**3 / np.expm1(x), x1, x2)
    return 15.0 / np.pi**4 * integral


DEAD_TYPES = [10, 11, 12, 13, 14, 15]

def fuv_luminosity(stars):
    L_fuv = np.zeros(len(stars))
    for i, s in enumerate(stars):
        stype = s.stellar_type.value_in(units.stellar_type)
        if stype in DEAD_TYPES:
            continue      # no radiation
        T = s.temperature.value_in(units.K)
        L = s.luminosity.value_in(units.LSun)
        L_fuv[i] = fuv_fraction(T) * L
    return L_fuv | units.LSun





# Use Ph4 and Seba to study the dynamics of cluster and their stellars' status in 2 Myr

def evolve_cluster(stars, converter, t_end=2 | units.Myr, n_snap=4, metallicity=0.02):
    stars = stars.copy()

    #initialize the dynamical and evolutional code
    gravity = Ph4(converter)
    gravity.particles.add_particles(stars)

    se = SeBa()
    se.parameters.metallicity = metallicity
    se.particles.add_particles(stars)

    #making channels between 3 parts: script, seba, ph4
    channel_se_stars = se.particles.new_channel_to(stars)
    channel_stars_gravity = stars.new_channel_to(gravity.particles)
    channel_gravity_stars = gravity.particles.new_channel_to(stars)

    M0 = stars.mass.sum()
    E0 = gravity.kinetic_energy + gravity.potential_energy
    dE_gravity = 0 | units.J 

    # make snapshots
    snaps = []
    for t in np.linspace(0, t_end.value_in(units.Myr), n_snap) | units.Myr:

        # Evolution of stars
        se.evolve_model(t)
        channel_se_stars.copy_attributes(["mass", "luminosity", "temperature", "stellar_type"])
        channel_stars_gravity.copy_attributes(["mass"])

        # Gravity evolution
        E_before = gravity.kinetic_energy + gravity.potential_energy
        gravity.evolve_model(t)
        E_after = gravity.kinetic_energy + gravity.potential_energy
        dE_gravity += E_after - E_before
        channel_gravity_stars.copy_attributes(["x", "y", "z", "vx", "vy", "vz"])

        # Store the FUV luminosity into sanps （L_fuv is set as an attribute here）
        # only consider the FUV from massive star (M>=8MSun)
        stars.L_fuv = 0 | units.LSun
        massive = stars[stars.mass >= (8 | units.MSun)]
        massive.L_fuv = fuv_luminosity(massive)
        snaps.append((t, stars.copy()))


        # stars.L_fuv = fuv_luminosity(stars)
        # snaps.append((t, stars.copy()))

    # check how much the system deviates from energy conservation
    print(f"relative error dE/E = {abs(dE_gravity / E0):.1e}")
    print(f"mass lost by stellar evolution = {(M0 - stars.mass.sum()).value_in(units.MSun):.2f} MSun")
    gravity.stop()
    se.stop()
    return snaps



# External FUV flux recieved by host stars (units in G0, FUV near the sun)

G0 = 1.6e-3 * units.erg * units.s**-1 * units.cm**-2

# The minimum distance is set to avoid the value blowing up
def fuv_flux_G0(stars, *, host_mass_limit=2 | units.MSun, d_min=100 | units.au):

    hosts = stars[stars.mass < host_mass_limit]
    sources = stars[stars.L_fuv > (0 | units.LSun)]

    flux = np.zeros(len(hosts)) | units.erg / units.s / units.cm**2
    for s in sources:                     # accumulate by radiation source
        d = (hosts.position - s.position).lengths()     # distance between every source to host
        d[d < d_min] = d_min                           
        flux += s.L_fuv / (4 * np.pi * d**2)

    return flux.value_in(G0)

# store all the snaps from every Q as a form(times, keys, m_star, Flux)
def flux_history(history, host_mass_limit=2 | units.MSun):
    
    t0, snap0 = history[0]
    hosts0 = snap0[snap0.mass < host_mass_limit]
    keys = hosts0.key
    m_star = hosts0.mass.value_in(units.MSun)

    times = []
    F_all = []
    for t, snapshot in history:
        # assmue that the hosts in every snaps are same as t=0 moment
        hosts = snapshot[snapshot.mass < host_mass_limit]
        if not np.array_equal(hosts.key, keys):
            raise ValueError(f"t = {t}, hosts are not same as initial")

        times.append(t.value_in(units.Myr))
        F_all.append(fuv_flux_G0(snapshot, host_mass_limit=host_mass_limit))

    return np.array(times), keys, m_star, np.array(F_all)




### UV-source proximity and irradiation-environment diagnostics

#These analyses require `clusters` and the high-density Ph4 snapshots in `snaps` from the preceding #cells. Distances are **3D**, measured in parsecs. Disk hosts are stars below $2\,M_\odot$; sources #are stars at or above $8\,M_\odot$. The **0.1 pc** cutoff is only a comparison threshold, **not** an #evaporation boundary.

def _uv_separation_squared_pc2(stars, source_mass=8, disk_mass_limit=2):
    """Squared 3D host-to-UV-source separations, in pc^2.

    Columns are UV sources (mass >= source_mass MSun); rows are disk hosts
    (mass < disk_mass_limit MSun). Returns a plain NumPy array.
    """
    hosts = stars[stars.mass < (disk_mass_limit | units.MSun)]
    sources = stars[stars.mass >= (source_mass | units.MSun)]
    if len(hosts) == 0:
        raise ValueError("No eligible disk hosts in this snapshot")
    if len(sources) == 0:
        raise ValueError("No massive UV sources in this snapshot")

    def positions_pc(particles):
        return np.column_stack((
            particles.x.value_in(units.pc),
            particles.y.value_in(units.pc),
            particles.z.value_in(units.pc),
        ))

    host_pos = positions_pc(hosts)
    source_pos = positions_pc(sources)
    delta = host_pos[:, None, :] - source_pos[None, :, :]
    return np.sum(delta**2, axis=2)

# Define diagnostics explicitly so they do not depend on undocumented
# helper functions inside cluster_tools.

def _xyz_pc(particles):
    # stacking the x,y,z coordinates into one column! 
    return np.column_stack((particles.x.value_in(units.pc), particles.y.value_in(units.pc), particles.z.value_in(units.pc),))

def _disk_host_source_distance_squared(stars):

    # Setting Disks/Radiating Stars
    hosts = stars[stars.mass < (2 | units.MSun)]
    sources = stars[stars.mass >= (8 | units.MSun)]

    # Sanity Checks :D 
    if len(sources) == 0:
        raise ValueError("No stars above the UV-source mass threshold")
    if len(hosts) == 0:
        raise ValueError("No stars below the disk-host mass threshold")

    # Finding the difference in coordinate distance for radiating hosts - disk sources
    delta = _xyz_pc(hosts)[:, None, :] - _xyz_pc(sources)[None, :, :]

    # 
    return np.sum(delta**2, axis=2)  # pc^2, numerical values

def nearest_uv_distance(stars):
    # taking the square root of the change 
    return np.sqrt(_disk_host_source_distance_squared(stars).min(axis=1))

def exposure_proxy(stars):
    # extracting r**2 for every distance between every star with a disk & every radiating star
    distance_sq_pc2 = _disk_host_source_distance_squared(stars)

    ### this part of the 
    
    # summing over every 1/r**2
    return np.sum(1.0 / distance_sq_pc2)

