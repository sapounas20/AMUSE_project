"""Clumpy (fractal-like) gas that moves with the stars, for FUV extinction and gas gravity.

The gas has two parts, whose masses decay as exp(-t / tau_gas):
  - a clumpy part: one small Plummer blob (scale h) centred on every star that is not a
    UV source, so the gas inherits the fractal structure of the stars. Each blob belongs
    to one star (matched by particle key) and moves with it: the blob is the gas envelope
    of that star. Stars within cavity_radius of a UV source at t = 0 get no blob
    (the massive stars have cleared their surroundings).
  - a diffuse part: one Plummer sphere fixed at the cluster centre.

The stars feel the gas gravity, but the gas does not feel the stars (one-way coupling).
Because a blob stays centred on its own star, it exerts no force on that star; on the
other stars it acts like extra, softened mass carried by its star.

The same gas model is used for
  1. the FUV extinction between every UV source and every disk host (column density), and
  2. the gravity of the gas on the stars, coupled to ph4 with a Bridge.

Positions are kept as plain numbers in pc and masses in MSun inside the gas model;
AMUSE quantities are used at the interfaces (Bridge, fluxes).
"""
import numpy as np
from amuse.units import units, constants
from amuse.couple import bridge
from amuse.community.ph4.interface import Ph4
from amuse.community.seba.interface import SeBa

from cluster_tools import G0, fuv_luminosity
from gas import plummer_column, fuv_optical_depth


# ============================================================
# 1. The gas model
# ============================================================

class GasModel:
    """Gas: Plummer blobs (clumpy part) plus one central Plummer sphere (diffuse part).

    clump_pos   : (P, 3) blob centres, in pc
    clump_mass  : (P,) initial blob masses, in MSun
    h           : blob scale radius, in pc
    diffuse_mass: initial mass of the central Plummer sphere, in MSun
    a_diffuse   : scale radius of the central Plummer sphere, in pc
    tau_gas     : gas removal timescale, in Myr (np.inf: gas never removed)
    clump_keys  : (P,) particle keys of the stars that carry the blobs.
                  None: the blobs stay at clump_pos (static gas, used in the tests).

    The attribute time_myr sets the time used by get_gravity_at_point and
    get_potential_at_point (the Bridge interface); update it before evolving the Bridge.

    Moving blobs: update_positions(stars) puts every blob on its star in the given
    particle set (e.g. a snapshot). During a Bridge run, follow(gravity.particles) makes
    the blobs read the current star positions from the gravity code at every kick;
    unfollow() stops this.
    """

    def __init__(self, clump_pos, clump_mass, h, diffuse_mass, a_diffuse, tau_gas,
                 clump_keys=None):
        self.clump_pos = np.asarray(clump_pos, dtype=float).reshape(-1, 3)
        self.clump_mass = np.asarray(clump_mass, dtype=float)
        self.h = float(h)
        self.diffuse_mass = float(diffuse_mass)
        self.a_diffuse = float(a_diffuse)
        self.tau_gas = float(tau_gas)
        self.time_myr = 0.0
        self.clump_keys = None if clump_keys is None else np.asarray(clump_keys, dtype=np.uint64)
        self._followed = None       # particle set the blobs follow during a Bridge run
        self._follow_index = None   # index of each blob's star in that set

    # --- moving blobs ----------------------------------------------------

    def _index_in(self, particles):
        """Index of the star that carries each blob, in the given particle set."""
        keys = np.asarray(particles.key, dtype=np.uint64)
        order = np.argsort(keys)
        pos = np.searchsorted(keys, self.clump_keys, sorter=order)
        pos = np.clip(pos, 0, len(keys) - 1)
        index = order[pos]
        if not np.array_equal(keys[index], self.clump_keys):
            raise ValueError("some stars that carry gas blobs are missing from the particle set")
        return index

    def update_positions(self, particles):
        """Put every blob on the current position of its star in particles.
        Does nothing for static gas (clump_keys None)."""
        if self.clump_keys is None or len(self.clump_keys) == 0:
            return
        index = self._index_in(particles)
        self.clump_pos = particles.position.value_in(units.pc)[index]

    def follow(self, particles):
        """Let the blobs follow the stars in particles (e.g. gravity.particles of ph4):
        the gravity methods then read the current star positions at every call."""
        if self.clump_keys is None or len(self.clump_keys) == 0:
            return
        self._followed = particles
        self._follow_index = self._index_in(particles)
        self.clump_pos = particles.position.value_in(units.pc)[self._follow_index]

    def unfollow(self):
        """Stop following; the blobs keep their last positions."""
        self._followed = None
        self._follow_index = None

    def _refresh(self):
        """Read the current star positions if the blobs are following a particle set."""
        if self._followed is not None:
            self.clump_pos = self._followed.position.value_in(units.pc)[self._follow_index]

    # --- time dependence -------------------------------------------------

    def factor(self, t_myr):
        """Fraction of the initial gas mass left at time t_myr."""
        return np.exp(-t_myr / self.tau_gas)

    def total_mass(self, t_myr=0.0):
        """Total gas mass at time t_myr, in MSun."""
        return (self.clump_mass.sum() + self.diffuse_mass) * self.factor(t_myr)

    # --- extinction ------------------------------------------------------

    def column(self, source_pos, host_pos, t_myr, chunk=500):
        """Gas surface density between one source and many hosts at time t_myr, in MSun / pc^2.

        source_pos : (3,) in pc;  host_pos : (N, 3) in pc
        Each blob contributes a Plummer line integral (same formula as gas.plummer_column,
        with the blob centre as origin). Blobs are handled in chunks to limit memory use.
        """
        host_pos = np.asarray(host_pos, dtype=float)
        source_pos = np.asarray(source_pos, dtype=float)

        total = np.zeros(len(host_pos))
        if self.diffuse_mass > 0:
            total += plummer_column(source_pos, host_pos, self.diffuse_mass, self.a_diffuse)

        # Geometry of the segments, the same for every blob
        d = host_pos - source_pos
        length = np.linalg.norm(d, axis=1)
        e = d / length[:, None]

        h2 = self.h**2
        for start in range(0, len(self.clump_mass), chunk):
            xp = self.clump_pos[start:start + chunk]          # (p, 3) blob centres
            mp = self.clump_mass[start:start + chunk]         # (p,)
            w = source_pos - xp                               # source position relative to each blob
            u1 = w @ e.T                                      # (p, N) source end along each line
            u2 = u1 + length[None, :]                         # (p, N) host end
            b2 = np.clip(np.sum(w**2, axis=1)[:, None] - u1**2, 0.0, None)
            A2 = h2 + b2

            def F(u):
                return u * (2 * u**2 + 3 * A2) / (3 * A2**2 * (A2 + u**2)**1.5)

            total += np.sum(3 * mp[:, None] * h2 / (4 * np.pi) * (F(u2) - F(u1)), axis=0)

        return total * self.factor(t_myr)

    # --- gravity (Bridge interface) --------------------------------------

    def _field_pc(self, pos, chunk=500):
        """For positions pos (N, 3) in pc, return
        S   : (N, 3) with acceleration = -G * S, S in MSun / pc^2
        phi : (N,)  with potential    = -G * phi, phi in MSun / pc
        for the gas at its initial mass."""
        S = np.zeros_like(pos)
        phi = np.zeros(len(pos))

        if self.diffuse_mass > 0:
            r2 = np.sum(pos**2, axis=1) + self.a_diffuse**2
            S += self.diffuse_mass * pos / r2[:, None]**1.5
            phi += self.diffuse_mass / np.sqrt(r2)

        h2 = self.h**2
        for start in range(0, len(self.clump_mass), chunk):
            xp = self.clump_pos[start:start + chunk]
            mp = self.clump_mass[start:start + chunk]
            dr = pos[None, :, :] - xp[:, None, :]             # (p, N, 3)
            r2 = np.sum(dr**2, axis=2) + h2                   # (p, N)
            S += np.sum(mp[:, None, None] * dr / r2[:, :, None]**1.5, axis=0)
            phi += np.sum(mp[:, None] / np.sqrt(r2), axis=0)
        return S, phi

    def get_gravity_at_point(self, eps, x, y, z):
        """Gas acceleration at the given positions (AMUSE quantities), at time self.time_myr.
        eps is ignored: the gas is already softened by h and a_diffuse."""
        self._refresh()
        pos = np.column_stack([np.atleast_1d(x.value_in(units.pc)),
                               np.atleast_1d(y.value_in(units.pc)),
                               np.atleast_1d(z.value_in(units.pc))])
        S, _ = self._field_pc(pos)
        acc = -constants.G * (S * self.factor(self.time_myr) | units.MSun / units.pc**2)
        return acc[:, 0], acc[:, 1], acc[:, 2]

    def get_potential_at_point(self, eps, x, y, z):
        """Gas potential at the given positions (AMUSE quantities), at time self.time_myr."""
        self._refresh()
        pos = np.column_stack([np.atleast_1d(x.value_in(units.pc)),
                               np.atleast_1d(y.value_in(units.pc)),
                               np.atleast_1d(z.value_in(units.pc))])
        _, phi = self._field_pc(pos)
        return -constants.G * (phi * self.factor(self.time_myr) | units.MSun / units.pc)

    # --- saving and loading, for reproducibility -------------------------

    def save(self, filename):
        """Save the gas model (blob positions as they are now, e.g. at t = 0)."""
        keys = np.zeros(0, dtype=np.uint64) if self.clump_keys is None else self.clump_keys
        np.savez(filename, clump_pos=self.clump_pos, clump_mass=self.clump_mass, h=self.h,
                 diffuse_mass=self.diffuse_mass, a_diffuse=self.a_diffuse, tau_gas=self.tau_gas,
                 clump_keys=keys, moving=self.clump_keys is not None)

    @classmethod
    def load(cls, filename):
        d = np.load(filename)
        keys = d["clump_keys"] if ("moving" in d and bool(d["moving"])) else None
        return cls(d["clump_pos"], d["clump_mass"], float(d["h"]), float(d["diffuse_mass"]),
                   float(d["a_diffuse"]), float(d["tau_gas"]), clump_keys=keys)


def make_gas_model(stars, eps=0.3, h=0.05 | units.pc, diffuse_fraction=0.3,
                   a_diffuse=0.6 | units.pc, cavity_radius=0.1 | units.pc,
                   source_mass=8 | units.MSun, tau_gas=0.5):
    """Build a GasModel whose blobs move with the stars (use the stars at t = 0, centred on the origin).

    eps              : star formation efficiency; total gas mass = M_stars (1 - eps) / eps
    h                : scale radius of the gas blob centred on each non-source star
    diffuse_fraction : fraction of the gas mass in the central Plummer sphere
    a_diffuse        : scale radius of that sphere
    cavity_radius    : stars closer than this to a UV source get no blob (0: no cavities)
    source_mass      : stars at or above this mass are UV sources
    tau_gas          : gas removal timescale in Myr
    """
    m_gas = stars.mass.sum().value_in(units.MSun) * (1 - eps) / eps
    pos = stars.position.value_in(units.pc)
    is_source = stars.mass >= source_mass

    # Clumpy part: one Plummer blob centred on every non-source star; remember which star
    keys = np.asarray(stars.key, dtype=np.uint64)
    clump_pos = pos[~is_source]
    clump_keys = keys[~is_source]

    # Cavities: no blobs on stars near the UV sources at t = 0 (these stars stay without a blob)
    r_cav = cavity_radius.value_in(units.pc)
    if r_cav > 0 and np.any(is_source):
        dist = np.linalg.norm(clump_pos[:, None, :] - pos[is_source][None, :, :], axis=2)
        keep = dist.min(axis=1) >= r_cav
        clump_pos = clump_pos[keep]
        clump_keys = clump_keys[keep]

    m_clumps = (1 - diffuse_fraction) * m_gas
    clump_mass = np.full(len(clump_pos), m_clumps / len(clump_pos))

    return GasModel(clump_pos, clump_mass, h.value_in(units.pc), diffuse_fraction * m_gas,
                    a_diffuse.value_in(units.pc), tau_gas, clump_keys=clump_keys)


# ============================================================
# 2. Virial ratio including the gas
# ============================================================

def virial_ratio_with_gas(stars, gas, t_myr=0.0):
    """Return (Q_total, Q_stars_only) where
    Q_total = T / |W_ss + sum m r . a_gas|  (virial term of the gas force),
    Q_stars_only = T / |W_ss|.
    The blobs are first put on the stars in this particle set."""
    T = stars.kinetic_energy().value_in(units.J)
    W = stars.potential_energy().value_in(units.J)
    gas.update_positions(stars)
    gas.time_myr = t_myr
    ax, ay, az = gas.get_gravity_at_point(0 | units.pc, stars.x, stars.y, stars.z)
    V_gas = (stars.mass * (stars.x * ax + stars.y * ay + stars.z * az)).sum().value_in(units.J)
    return T / abs(W + V_gas), T / abs(W)


def rescale_to_virial_ratio_with_gas(stars, gas, Q):
    """Scale all stellar velocities by one factor so that T / |W_ss + V_gas| = Q at t = 0."""
    Q_now, _ = virial_ratio_with_gas(stars, gas, 0.0)
    stars.velocity = stars.velocity * np.sqrt(Q / Q_now)
    return stars


# ============================================================
# 3. Cluster evolution: ph4 + gas gravity (Bridge) + SeBa
# ============================================================

def evolve_cluster_gas(stars, converter, gas, t_end=2 | units.Myr, n_snap=100,
                       metallicity=0.02, bridge_dt=0.01 | units.Myr, source_mass=8 | units.MSun):
    """Like cluster_tools.evolve_cluster, but the stars also feel the gas gravity through a Bridge.
    The gas mass in each snapshot interval is taken at the middle of that interval.
    The gas blobs move with their stars: at every Bridge kick they sit on the current
    star positions in ph4.
    Stars at or above source_mass are the UV sources (L_fuv > 0).
    Returns a list of (time, Particles) snapshots with L_fuv set for the UV sources."""
    stars = stars.copy()

    gravity = Ph4(converter)
    gravity.particles.add_particles(stars)

    se = SeBa()
    se.parameters.metallicity = metallicity
    se.particles.add_particles(stars)

    channel_se_stars = se.particles.new_channel_to(stars)
    channel_stars_gravity = stars.new_channel_to(gravity.particles)
    channel_gravity_stars = gravity.particles.new_channel_to(stars)

    # Blobs follow the stars in ph4 (this also puts them on the initial positions)
    gas.follow(gravity.particles)

    # One-way Bridge: ph4 feels the gas, the gas does not feel the stars
    system = bridge.Bridge(use_threading=False)
    system.add_system(gravity, (gas,))
    system.timestep = bridge_dt

    M0 = stars.mass.sum()
    snaps = []
    t_prev = 0 | units.Myr
    try:
        for t in np.linspace(0, t_end.value_in(units.Myr), n_snap) | units.Myr:

            # Stellar evolution, then pass the masses to ph4
            se.evolve_model(t)
            channel_se_stars.copy_attributes(["mass", "luminosity", "temperature", "stellar_type"])
            channel_stars_gravity.copy_attributes(["mass"])

            # Gravity of stars + gas, with the gas mass of the middle of this interval
            gas.time_myr = 0.5 * (t_prev + t).value_in(units.Myr)
            if t > t_prev:
                system.evolve_model(t)
            channel_gravity_stars.copy_attributes(["x", "y", "z", "vx", "vy", "vz"])

            # FUV luminosity of the UV sources only
            stars.L_fuv = 0 | units.LSun
            massive = stars[stars.mass >= source_mass]
            massive.L_fuv = fuv_luminosity(massive)
            snaps.append((t, stars.copy()))
            t_prev = t
    finally:
        gas.unfollow()
        gravity.stop()
        se.stop()

    print(f"mass lost by stellar evolution = {(M0 - stars.mass.sum()).value_in(units.MSun):.2f} MSun")
    return snaps


def half_mass_radius(stars):
    """Radius around the centre of mass that contains half of the stellar mass, in pc."""
    r = (stars.position - stars.center_of_mass()).lengths().value_in(units.pc)
    order = np.argsort(r)
    cum = np.cumsum(stars.mass.value_in(units.MSun)[order])
    return r[order][np.searchsorted(cum, 0.5 * cum[-1])]


def structure_parameter(stars, axis=2):
    """Cartwright & Whitworth (2004) structure parameter Q = m_bar / s_bar of the stars
    projected along axis (0, 1 or 2). Q < 0.8: substructured, Q > 0.8: smooth and
    centrally concentrated.
    m_bar: total length of the minimum spanning tree / sqrt(N * A), A = pi R^2,
    s_bar: mean separation / R, with R the largest projected distance from the centre."""
    from scipy.spatial.distance import pdist, squareform
    from scipy.sparse.csgraph import minimum_spanning_tree

    p = np.delete(stars.position.value_in(units.pc), axis, axis=1)
    p = p - p.mean(axis=0)
    n = len(p)
    R = np.max(np.linalg.norm(p, axis=1))
    d = pdist(p)
    m_bar = minimum_spanning_tree(squareform(d)).sum() / np.sqrt(n * np.pi * R**2)
    s_bar = d.mean() / R
    return m_bar / s_bar


def velocity_dispersion_1d(stars):
    """One-dimensional velocity dispersion of the stars (mean of the x, y, z dispersions), in km/s."""
    v = stars.velocity.value_in(units.kms)
    return np.mean(np.std(v, axis=0))


# ============================================================
# 4. FUV flux with extinction by the gas model
# ============================================================

def fuv_flux_gas_G0(stars, gas, t_myr, *, host_mass_limit=2 | units.MSun, d_min=100 | units.au):
    """Like cluster_tools.fuv_flux_G0, with each source attenuated by exp(-tau_FUV)
    through the gas model at time t_myr. The blobs are first put on the stars in this
    particle set (e.g. the snapshot at t_myr). Returns the flux at each host in G0."""
    gas.update_positions(stars)
    hosts = stars[stars.mass < host_mass_limit]
    sources = stars[stars.L_fuv > (0 | units.LSun)]
    host_pos = hosts.position.value_in(units.pc)

    flux = np.zeros(len(hosts)) | units.erg / units.s / units.cm**2
    for s in sources:
        d = (hosts.position - s.position).lengths()
        d[d < d_min] = d_min
        sigma = gas.column(s.position.value_in(units.pc), host_pos, t_myr)
        flux += s.L_fuv / (4 * np.pi * d**2) * np.exp(-fuv_optical_depth(sigma))
    return flux.value_in(G0)


def flux_history_gas(history, gas, host_mass_limit=2 | units.MSun):
    """Like cluster_tools.flux_history, with extinction by the gas model.
    Returns (times in Myr, host keys, host masses in MSun, F (n_snap, n_host) in G0)."""
    t0, snap0 = history[0]
    hosts0 = snap0[snap0.mass < host_mass_limit]
    keys = hosts0.key
    m_star = hosts0.mass.value_in(units.MSun)

    times = []
    F_all = []
    for t, snapshot in history:
        hosts = snapshot[snapshot.mass < host_mass_limit]
        if not np.array_equal(hosts.key, keys):
            raise ValueError(f"t = {t}, hosts are not same as initial")
        t_myr = t.value_in(units.Myr)
        times.append(t_myr)
        F_all.append(fuv_flux_gas_G0(snapshot, gas, t_myr, host_mass_limit=host_mass_limit))

    return np.array(times), keys, m_star, np.array(F_all)
