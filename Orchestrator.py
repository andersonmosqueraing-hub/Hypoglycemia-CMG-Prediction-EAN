"""
run_experiments.py
------------------
Runs every Jupyter notebook in the experiment folders, one after another.
A notebook starts only when the previous one has finished.

Order:
    - folders in the order listed in FOLDERS
    - notebooks inside each folder sorted by name (natural order, so
      "Exp 2" runs before "Exp 10")

Each notebook:
    - runs with its own folder as the working directory (so relative imports
      and paths behave the same as when you open it in Jupyter)
    - is saved in place with its outputs, so the results DataFrames stay
      inside the notebook (same as running it by hand)

Usage:
    python run_experiments.py                 # run everything
    python run_experiments.py --dry-run       # only list the run order
    python run_experiments.py --stop-on-error # stop at the first failure

Requirements (same Python environment you use for the notebooks):
    pip install nbclient nbformat ipykernel
"""

import argparse
import asyncio
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


# =============================================================================
# CONFIGURATION
# =============================================================================

_ROOT = Path(r"C:\Users\Mosqu\OneDrive - The University of Texas at Austin"
             r"\Articulo Giammarino\Hypoglycemia-CMG-Prediction-EAN")

FOLDERS = [
    _ROOT / "3. Formulation A - Four Class Classifier",
    _ROOT / "4. Formulation B - Multi-label Classifier",
    _ROOT / "5. Formulation C - One vs Rest binary classifiers",
    _ROOT / "6. Final Model",
]

RECURSIVE = False      # True: also run notebooks inside subfolders
CELL_TIMEOUT = None    # seconds per cell; None = no limit (long tuning runs)
KERNEL_NAME = None     # None = use the kernel stored in each notebook


# =============================================================================
# HELPERS
# =============================================================================

def _natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def find_notebooks(folder):
    pattern = "**/*.ipynb" if RECURSIVE else "*.ipynb"
    notebooks = [
        p for p in folder.glob(pattern)
        if ".ipynb_checkpoints" not in p.parts and not p.name.startswith((".", "~$"))
    ]
    return sorted(notebooks, key=_natural_key)


def run_notebook(path):
    """Execute one notebook and save it in place. Returns (status, error)."""
    nb = nbformat.read(path, as_version=4)

    kwargs = dict(
        timeout=CELL_TIMEOUT,
        resources={"metadata": {"path": str(path.parent)}},   # working directory
    )
    if KERNEL_NAME:
        kwargs["kernel_name"] = KERNEL_NAME

    client = NotebookClient(nb, **kwargs)

    try:
        client.execute()
        return "OK", ""
    except CellExecutionError as e:
        # first line of the error (e.g. "ValueError: ...")
        lines = [l for l in str(e).splitlines() if l.strip()]
        return "FAILED", lines[-1] if lines else "CellExecutionError"
    except Exception as e:
        return "FAILED", f"{type(e).__name__}: {e}"
    finally:
        nbformat.write(nb, path)   # keep outputs, including the error if it failed


def _fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Run experiment notebooks sequentially.")
    parser.add_argument("--dry-run", action="store_true", help="only list the run order")
    parser.add_argument("--stop-on-error", action="store_true", help="stop at the first failure")
    args = parser.parse_args()

    # Windows: Jupyter kernels need the selector event loop
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    queue = []
    for folder in FOLDERS:
        if not folder.is_dir():
            print(f"[skip] folder not found: {folder}")
            continue
        queue += find_notebooks(folder)

    print(f"{len(queue)} notebooks to run:")
    for i, nb in enumerate(queue, 1):
        print(f"  {i:2d}. {nb.parent.name} / {nb.name}")

    if args.dry_run or not queue:
        return

    summary = []
    total_start = time.time()

    for i, nb in enumerate(queue, 1):
        print(f"\n[{i}/{len(queue)}] {nb.parent.name} / {nb.name} ... ", end="", flush=True)
        start = time.time()
        status, error = run_notebook(nb)
        elapsed = time.time() - start
        print(f"{status} ({_fmt(elapsed)})" + (f"\n    {error}" if error else ""))

        summary.append((nb, status, elapsed, error))

        if status != "OK" and args.stop_on_error:
            print("\nStopping (--stop-on-error).")
            break

    print("\n" + "=" * 70)
    print(f"Finished in {_fmt(time.time() - total_start)}")
    for nb, status, elapsed, error in summary:
        print(f"  {status:6s}  {_fmt(elapsed)}  {nb.parent.name} / {nb.name}")

    not_run = len(queue) - len(summary)
    if not_run:
        print(f"  ({not_run} notebooks not run)")

    sys.exit(0 if all(s == "OK" for _, s, _, _ in summary) and not not_run else 1)


if __name__ == "__main__":
    main()
