# Star clusters and protoplanetary disk evolution with AMUSE

This project investigates how the initial virial ratio of a young stellar cluster affects the FUV irradiation and survival of protoplanetary disks around low-mass stars. It combines stellar dynamics and evolution with viscous disk evolution and external photoevaporation, and compares simulations with and without residual cluster gas.

## Project structure

| File | Purpose |
| --- | --- |
| `Simulation.ipynb` | Baseline workflow without cluster gas: generate clusters, evolve stars, calculate FUV exposure, evolve disks, and plot results. |
| `simulation_gas.ipynb` | Workflow including moving gas clumps, diffuse gas, FUV extinction, and gas gravity; includes comparisons with saved baseline results. |
| `cluster_tools.py` | Fractal cluster initial conditions, Ph4 + SeBa evolution, FUV luminosities and flux histories, and UV proximity diagnostics. |
| `make_disks.py` | Disk initialization, VADER viscous evolution, FRIED-driven mass removal, and disk population evolution. |
| `fried.py` | Load and interpolate the FRIED v2 external photoevaporation grid. |
| `gas.py` | Plummer gas column densities, exponential gas removal, and conversion to FUV optical depth. |
| `gas_cluster.py` | Moving clump and diffuse gas model, Bridge coupling, virial rescaling, and attenuated flux histories. |
| `FRIEDgrid/` | External FRIED grid data; see its README for column definitions. |
| `data/` | Generated snapshots, flux histories, gas models, and disk results. |

## Physical and numerical model

### Stars and radiation

The default cluster contains 1,000 stars with a Kroupa mass distribution between 0.08 and 100 solar masses, a fractal dimension of 1.6, and a virial radius of 1 pc. The random seed is 42. The notebooks compare initial virial ratios `Q = 0.25, 0.5, 0.75`, with the same initial stellar masses and positions and different velocity scaling.

Ph4 evolves the stellar dynamics, while SeBa supplies stellar evolution and changing masses. Runs extend to 2 Myr. Stars below 2 solar masses host disks; stars at or above 8 solar masses contribute FUV radiation. FUV luminosities are estimated by integrating the blackbody fraction between 6 and 13.6 eV using the stellar temperatures and luminosities from SeBa. Fluxes sum the inverse-square contributions of the sources, with a minimum separation of 100 au, and are expressed in Habing units:

```text
1 G0 = 1.6 × 10^-3 erg s^-1 cm^-2
```

### Disks

Each host starts with a disk mass of `0.05 × M_star` and radius `100 au × sqrt(M_star / M_sun)`, with characteristic radius `r_c = R_disk / 2`. VADER evolves a one-dimensional viscous disk with an initial Lynden-Bell & Pringle profile and default viscosity parameter `alpha = 0.005`.

External photoevaporation uses the FRIED v2 grid. The model finds the ring with the largest predicted mass-loss rate, removes gas outside `0.9 × r_edge`, and then evolves the disk viscously. The time step adapts to the available outer disk mass, with a default maximum of 10,000 years. A disk is classified as dispersed below 0.03 Earth masses.

### Residual gas

The gas workflow adds a Plummer blob attached to each eligible non-source star and a diffuse Plummer sphere fixed at the origin. Stars within the initial UV-source cavities receive no blob. The blobs follow their stars, and the same gas distribution supplies both gravitational forces and FUV attenuation through `exp(-tau_FUV)`.

The initial gas mass is `M_stars × (1 - EPS) / EPS`, and both gas components decay as `exp(-t / TAU_GAS)`. Default notebook settings are:

| Parameter | Value |
| --- | --- |
| Star formation efficiency `EPS` | 0.3 |
| Clump scale radius `H_CLUMP` | 0.05 pc |
| Diffuse gas mass fraction | 0.3 |
| Diffuse Plummer scale radius | Initial stellar half-mass radius / 1.305 |
| Initial cavity radius | 0.1 pc |
| Gas removal timescale `TAU_GAS` | 0.5 Myr |
| Bridge time step | 0.01 Myr |
| Number of snapshots | 100 |

Bridge couples gas gravity to Ph4 in one direction: stars feel the gas, while the gas follows the prescribed model. This is a prescribed gas distribution rather than a hydrodynamical calculation. Initial velocities are rescaled using the stellar potential energy plus the gas force virial term, so `Q` includes the gas contribution.

## Requirements and setup

Use a Python environment containing:

- AMUSE, including working **Ph4**, **SeBa**, **VADER**, and **fractalcluster** community codes.
- NumPy, SciPy, and Matplotlib.
- Jupyter Notebook or JupyterLab, or an IDE capable of running notebooks.
- AMUSE-format snapshot I/O support for saving and loading particle sets.

The repository does not currently provide a pinned environment or dependency installation file. AMUSE community workers must be installed and available to the notebook kernel; importing the Python interfaces alone does not verify that the workers can run.

Place the FRIED v2 data in `FRIEDgrid/`. The default `load_fried("FRIEDgrid")` call expects these six comma-delimited files:

```text
FRIEDV2_0p1Msol_fPAH1p0_growth.dat
FRIEDV2_0p3Msol_fPAH1p0_growth.dat
FRIEDV2_0p6Msol_fPAH1p0_growth.dat
FRIEDV2_1p0Msol_fPAH1p0_growth.dat
FRIEDV2_1p5Msol_fPAH1p0_growth.dat
FRIEDV2_3p0Msol_fPAH1p0_growth.dat
```

The data source referenced by the notebooks is [FRIEDgrid](https://github.com/thaworth-qmul/FRIEDgrid). Check that downloaded filenames match those expected by `fried.py`. The default sub-grid uses `f_PAH = 1` and grain growth.

Create the output directory if needed, then launch Jupyter from this project directory so relative imports and data paths resolve correctly:

```bash
mkdir -p data
jupyter lab
```

Most contents of `data/` and `FRIEDgrid/` are excluded by `.gitignore`; a checkout may require downloading the grid and generating simulation outputs.

## Running the notebooks

### Baseline without gas

Open `Simulation.ipynb` and execute the cells in order:

1. Import the modules and generate the three initial clusters.
2. Set `RUN_PH4 = True` to evolve the clusters and save snapshots. The current notebook uses 20 snapshots over 2 Myr.
3. Calculate proximity diagnostics and save FUV flux histories.
4. Initialize disk populations and load the FRIED grid.
5. Run the disk model checks, then evolve and analyze the disk populations.

Set `RUN_DISKS = True` to calculate disk evolution. `MAX_HOSTS` limits the number of disks evolved per cluster; the current baseline value is 330. Use a smaller number for a trial run or `None` for all hosts.

### With gas

Open `simulation_gas.ipynb` and execute the cells in order. Review the parameter cell before running. Set `RUN_PH4_GAS = True` to evolve clusters with gas and `RUN_DISKS = True` to evolve their disks. The current `MAX_HOSTS = 20` limits the disk calculation per cluster; set it to `None` for the full population.

The notebook includes gas model checks, cluster structure diagnostics, attenuated FUV histories, and disk survival plots. Generate the baseline outputs first if you want the plots to include comparisons with the simulation without gas.

### Reusing saved results

Set `RUN_PH4` or `RUN_PH4_GAS` to `False` to load existing snapshots, and `RUN_DISKS = False` to load existing disk results. The corresponding files must already exist. Run the preceding setup cells even when loading outputs.

**Keep snapshots and flux tables from the same run together.** Disk evolution matches flux columns to AMUSE particle keys. Regenerating a cluster can change those keys even when the seed reproduces the same masses and positions. Gas models also store the keys of the stars carrying their blobs. Re-running calculations writes to the same filenames, so preserve outputs separately when changing parameters.

## Saved outputs

Baseline files are written under `data/` using the cluster label, such as `Q=0.25`:

| Filename pattern | Contents |
| --- | --- |
| `Snapshot_times_{label}.npy` | Snapshot times in Myr. |
| `Snapshot_{label}_{index:04d}.amuse` | Stellar snapshots with particle keys and physical attributes. |
| `Flux_history_{label}.npz` | `times_myr`, host `keys`, stellar masses `m_star` in solar masses, and `F_G0`. |
| `Disk_results_{label}.npz` | Disk histories, identifiers, initial masses, fluxes, and dispersal times. |

Gas runs use `Snapshot_times_gas_*`, `Snapshot_gas_*`, `Flux_history_gas_*`, and `Disk_results_gas_*`. They also save `Gas_model_{label}.npz` for the initial gas distribution and its host keys.

Disk result histories have shape `(n_snapshots, n_disks)`:

| Field | Meaning and units |
| --- | --- |
| `mass` | Remaining disk gas mass, solar masses. |
| `r90` | Radius enclosing 90% of disk mass, au. |
| `r_edge` | Photoevaporating edge, au. |
| `mdot_ext` | External mass-loss rate, solar masses/year. |
| `m_acc`, `m_wind` | Cumulative accreted and externally removed mass, solar masses. |
| `t_dispersal` | Dispersal time per disk in Myr; `NaN` means it survived to the end of the run. |

The result archives also include `times_myr`, `keys`, `host_index`, `initial_mass_msun`, and `flux_G0`. The enclosed-mass radius `r90` and photoevaporating edge `r_edge` measure different disk properties.

## Interpolation limits

The FRIED implementation clamps disk radius to 5–500 au, surface density at 1 au to 1–100,000 g/cm², FUV flux to 1–100,000 G0, and stellar mass to 0.1–3 solar masses. Below the minimum surface density, the mass-loss rate is additionally scaled down in proportion to surface density. These bounds matter when interpreting strongly shielded disks or hosts below the minimum grid mass: fluxes below 1 G0 use the grid's 1 G0 boundary.
