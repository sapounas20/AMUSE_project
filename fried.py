import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

FRIED_MASSES = [0.1, 0.3, 0.6, 1.0, 1.5, 3.0]   # stellar masses of the grid files, MSun

# Ranges covered by the grid; inputs outside are clamped to the nearest edge
R_RANGE = (5.0, 500.0)      # disk outer radius R_d, au
S_RANGE = (1.0, 1e5)        # Sigma at 1 au, g/cm^2
F_RANGE = (1.0, 1e5)        # FUV flux, G0

def load_fried(data_dir, f_pah="1p0", dust="growth"):
    """Read the FRIED v2 grid. Returns a dict {stellar mass: interpolator}.
    Each interpolator maps (log10 R_d, log10 Sigma_1au, log10 F) to log10 Mdot."""
    grid = {}
    for m in FRIED_MASSES:
        tag = f"{m:.1f}".replace(".", "p")                  # 0.3 -> "0p3"
        filename = os.path.join(data_dir, f"FRIEDV2_{tag}Msol_fPAH{f_pah}_{dust}.dat")
        data = np.loadtxt(filename, delimiter=",")

        # The three input coordinates of every row, in log10
        log_r = np.log10(data[:, 1])
        log_s = np.log10(data[:, 2])
        log_f = np.log10(data[:, 4])

        # The distinct values along each axis (10, 6 and 6 of them)
        axes = [np.unique(log_r), np.unique(log_s), np.unique(log_f)]

        # Put every row's log10 Mdot into a 3D cube at its (R_d, Sigma_1au, F) position
        cube = np.zeros((len(axes[0]), len(axes[1]), len(axes[2])))
        cube[np.searchsorted(axes[0], log_r),
             np.searchsorted(axes[1], log_s),
             np.searchsorted(axes[2], log_f)] = data[:, 5]

        grid[m] = RegularGridInterpolator(axes, cube)
    return grid

def fried_mdot(grid, m_star, r_d, sigma_out, flux):
    """External photoevaporation rate from FRIED, in MSun/yr.
    m_star in MSun, r_d in au, sigma_out = Sigma(R_d) in g/cm^2, flux in G0.
    r_d and sigma_out may be arrays."""
    r_d = np.asarray(r_d, dtype=float)
    sigma_out = np.asarray(sigma_out, dtype=float)

    # FRIED disks have Sigma ~ 1/r, so Sigma_1au = Sigma(R_d) * (R_d / 1 au)
    sigma_1au = sigma_out * r_d

    # Below the lightest grid disk, assume a mass-limited wind: Mdot scales with Sigma
    scale = np.minimum(sigma_1au / S_RANGE[0], 1.0)

    sigma_1au = np.clip(sigma_1au, *S_RANGE)
    r_d = np.clip(r_d, *R_RANGE)
    flux = np.clip(flux, *F_RANGE)

    log_r, log_s, log_f = np.broadcast_arrays(np.log10(r_d), np.log10(sigma_1au), np.log10(flux))
    points = np.column_stack([log_r.ravel(), log_s.ravel(), log_f.ravel()])

    # Interpolate linearly in stellar mass between the two neighbouring grid masses
    m = float(np.clip(m_star, FRIED_MASSES[0], FRIED_MASSES[-1]))
    k = int(np.searchsorted(FRIED_MASSES, m))               # first grid mass >= m
    if FRIED_MASSES[k] == m:
        log_mdot = grid[FRIED_MASSES[k]](points)
    else:
        m0, m1 = FRIED_MASSES[k - 1], FRIED_MASSES[k]
        w = (m - m0) / (m1 - m0)
        log_mdot = (1 - w) * grid[m0](points) + w * grid[m1](points)

    return scale * 10.0**log_mdot.reshape(log_r.shape)