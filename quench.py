#!/usr/bin/env python3
"""
quench.py — main driver
Loads cases from case.py, TP profiles from tpx.py,
and runs placeholder quench analysis or plotting.
"""

from pathlib import Path
import case
import tpx

def main():
    # --- 1. build the grid of cases ---
    n_grid, co_grid, teq_grid = case.build_grids()
    cases = case.build_cases(n_grid, co_grid, teq_grid)
    print(f"{len(cases)} total cases loaded.")

    # --- 2. choose output directories ---
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/tp_plots").mkdir(exist_ok=True)
    case.save_cases_csv(cases, outdir="outputs")

    # --- 3. loop over cases ---
    for i, c in enumerate(cases):
        try:
            tp_path = tpx.tp_path_for_case(c)
            T, P = tpx.load_tp_dat(tp_path)
            outpath = tpx.plot_tp(T, P,
                                  outfile=f"outputs/tp_plots/{c.label}.png",
                                  title=c.label)
            print(f"[{i+1:03d}] OK: {tp_path.name} -> {outpath}")
        except FileNotFoundError:
            print(f"[{i+1:03d}] missing TP for {c.label}")
        except Exception as e:
            print(f"[{i+1:03d}] failed {c.label}: {e}")

    print("Done.")

if __name__ == "__main__":
    main()
