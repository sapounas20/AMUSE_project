import papermill as pm
from pathlib import Path
import time

PROJECT_DIR = Path(__file__).resolve().parent
NOTEBOOK = PROJECT_DIR / "Simulation.ipynb"
RESULTS_DIR = PROJECT_DIR / "results"

SEEDS = range(7, 11)

for seed in SEEDS:

    run_dir = RESULTS_DIR / f"seed_{seed:04d}"

    run_dir.mkdir(parents=True, exist_ok=True)

    output_notebook = run_dir / "Simulation.ipynb"

    print("\n" + "=" * 60)
    print(f"Starting simulation with seed {seed}")
    print("=" * 60)

    start = time.time()

    try:

        pm.execute_notebook(
            input_path=str(NOTEBOOK),
            output_path=str(output_notebook),

            kernel_name="amuse-env",

            parameters={
                "SEED": seed,
                "RUN_PH4": True,
                "RUN_DISKS": True,
                "MAX_HOSTS": 330,
                "N_SNAP": 20,
                "RUN_TESTS": False
            },

            cwd=str(PROJECT_DIR),
            log_output=True,
            execution_timeout=None
        )

        elapsed = time.time() - start

        (run_dir / "SUCCESS.txt").write_text(
            f"Seed: {seed}\n"
            f"Runtime: {elapsed:.2f} seconds\n"
        )

        print(
            f"Seed {seed} completed "
            f"in {elapsed / 60:.2f} minutes"
        )

    except Exception as error:

        (run_dir / "FAILED.txt").write_text(str(error))

        print(f"Seed {seed} failed: {error}")

        continue