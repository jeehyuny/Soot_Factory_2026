#!/usr/bin/env python3

"""
Jeehyun Yang, The University of Chicago, 2025
This module automatically runs quenching calculations for a grid of
atmospheric cases ([M/H], C/O, and Teq) in parallel, saving outputs and generating plots.

If you want to run only 10 cases, use:

python -m sootfactory.quench_parallel --limit 10 --parallel

"""

from __future__ import annotations

import os
import time
import datetime
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import config as C
from . import case, tpx, paths, io_utils, plots
from .solver import SolveConfig, solve_layers_parallel, compute_quench_and_write, compute_pah_ah_eq_profiles, mass_loading_to_density_kg_m3, pick_dominant_ah_pah_species, build_group_quench_profile 
from .ring_plots import generate_ring_plots_and_csv 
from .probe_atmosphere import append_log_row

# keep BLAS threads calm inside workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def run_one_case(c, class_map_csv=None):
    case_folder = paths.case_dir(c.label)

    # load TP
    tp_path = tpx.tp_path_for_case(c)
    T_grid, P_grid = tpx.load_tp_dat(tp_path)

    # configure and solve layers wrt normal target species only
    cfg = SolveConfig(
        mech_path=C.MECH,
        base_composition=c.comp,
        target_species=C.TARGET_SPECIES,
        P_target_bar=C.P_TARGET_BAR,
        Kzz_uniform_cm2_s=C.KZZ_UNIFORM_CM2_S,
        g_surface=C.G_PLANET,
        f_eff=C.F_EFF,
        try_vcs_first=True,
        rel_step=C.FD_REL_STEP,
        abs_min=C.FD_ABS_MIN,
        scheme=C.FD_SCHEME,
        max_workers=C.LAYER_WORKERS,
        outdir=str(case_folder),
        case_name=c.label,
        fail_log_name="equil_failures.csv",
    )
    res = solve_layers_parallel(T_grid, P_grid, cfg)
    summary_csv = compute_quench_and_write(T_grid, P_grid, res, cfg)
    
    # pick dominant AH / PAH species at targeted pressure
    rep_ah, rep_pah = pick_dominant_ah_pah_species(
        res=res,
        mech_path=C.MECH,
        cfg=cfg,
        P_grid=P_grid,
        species_dict_path=C.SPECIES_DICT,
        class_map_csv=class_map_csv,
    )

    rep_species = [sp for sp in [rep_ah, rep_pah] if sp is not None]
    if rep_species:
        cfg_groups = SolveConfig(
            mech_path=C.MECH,
            base_composition=c.comp,
            target_species=rep_species,
            Kzz_uniform_cm2_s=C.KZZ_UNIFORM_CM2_S,
            g_surface=C.G_PLANET,
            f_eff=C.F_EFF,
            P_target_bar=cfg.P_target_bar,
            try_vcs_first=True,
            rel_step=C.FD_REL_STEP,
            abs_min=C.FD_ABS_MIN,
            scheme=C.FD_SCHEME,
            max_workers=C.LAYER_WORKERS,
            outdir=str(case_folder),
            case_name=f"{c.label}_groups",
            fail_log_name="equil_failures_groups.csv",
        )
        res_groups = solve_layers_parallel(T_grid, P_grid, cfg_groups)

        # write per-species profiles for rep_ah and rep_pah into case_folder
        _ = compute_quench_and_write(T_grid, P_grid, res_groups, cfg_groups)

    else:
        res_groups = None
        print(f"[{c.label}] no representative AH or PAH species found")

    # AH / PAH equilibrium totals, use res_groups if available, else res
    res_for_groups = res_groups if res_groups is not None else res
    PAH_eq, AH_eq, PAH_mass_eq, AH_mass_eq = compute_pah_ah_eq_profiles(
        res_for_groups, cfg.mech_path, class_map_csv=class_map_csv
    )
    
    # build quenched group profiles if we have res_groups
    if res_groups is not None:
        PAH_q, idx_pah, Pq_pah = build_group_quench_profile(
            PAH_eq, res_groups, P_grid, rep_pah
        )
        AH_q,  idx_ah,  Pq_ah  = build_group_quench_profile(
            AH_eq,  res_groups, P_grid, rep_ah
        )
        PAH_mass_q, idx_pah, Pq_pah = build_group_quench_profile(
            PAH_mass_eq, res_groups, P_grid, rep_pah
        )
        AH_mass_q, idx_ah, Pq_ah  = build_group_quench_profile(
            AH_mass_eq,  res_groups, P_grid, rep_ah
        )
        # print(f"[{c.label}] PAH quench from {rep_pah} at P = {Pq_pah} Pa")
        # print(f"[{c.label}] AH  quench from {rep_ah}  at P = {Pq_ah} Pa")
    else:
        PAH_q = None
        AH_q = None
        PAH_mass_q = None
        AH_mass_q = None
    
    # densities from mass loading profiles (kg/m^3)
    AH_rho_eq  = mass_loading_to_density_kg_m3(T_grid, P_grid, AH_mass_eq)
    PAH_rho_eq = mass_loading_to_density_kg_m3(T_grid, P_grid, PAH_mass_eq)
    AH_rho_q  = mass_loading_to_density_kg_m3(T_grid, P_grid, AH_mass_q)
    PAH_rho_q = mass_loading_to_density_kg_m3(T_grid, P_grid, PAH_mass_q)

    profiles_csv = case_folder / f"{c.label}_AH_PAH_profiles.csv"

    write_ah_pah_profiles_csv(
        outpath=profiles_csv,
        T_grid=T_grid,
        P_grid=P_grid,
        AH_eq=AH_eq,
        AH_q=AH_q,
        AH_rho_eq=AH_rho_eq,
        AH_rho_q=AH_rho_q,
        PAH_eq=PAH_eq,
        PAH_q=PAH_q,
        PAH_rho_eq=PAH_rho_eq,
        PAH_rho_q=PAH_rho_q,
    )

    # Multi species plot: TP + timescales + mixing ratios for all profile CSVs
    title = rf"{c.label} ($K_{{\mathrm{{zz}}}}={C.KZZ_UNIFORM_CM2_S:.1e}$ cm$^2$ s$^{{-1}}$)"
    multi_png = case_folder / f"{c.label}_multi_species_plot.png"
    plots.plot_tp_timescales_mixing_multi(
        T_grid=T_grid,
        P_grid=P_grid,
        case_folder=case_folder,
        outfile=multi_png,
        title=title,
        PAH_eq=PAH_eq,
        AH_eq=AH_eq,
        PAH_quench=PAH_q,
        AH_quench=AH_q,
        rep_ah=rep_ah,
        rep_pah=rep_pah,
        PAH_mass_eq=PAH_mass_eq,
        AH_mass_eq=AH_mass_eq,
        PAH_mass_quench=PAH_mass_q,
        AH_mass_quench=AH_mass_q,
    )
    
    # Append one line to soot_precursors log
    append_log_row(c, case_folder, P_grid, AH_q, PAH_q, AH_rho_q, PAH_rho_q)

    return {
        "label": c.label,
        "tp": str(tp_path),
        "summary": summary_csv,
        "fail": res.get("fail_log"),
    }

def write_ah_pah_profiles_csv(
    outpath,
    T_grid,
    P_grid,
    AH_eq,
    AH_q,
    AH_rho_eq,
    AH_rho_q,
    PAH_eq,
    PAH_q,
    PAH_rho_eq,
    PAH_rho_q,
):
    idx = np.arange(len(T_grid))

    arr = np.column_stack([
        idx,
        T_grid,
        P_grid,
        AH_eq,
        AH_q,
        AH_rho_eq,
        AH_rho_q,
        PAH_eq,
        PAH_q,
        PAH_rho_eq,
        PAH_rho_q,
    ])

    header = (
        "index,"
        "T[K],"
        "P[Pa],"
        "AH_eq,"
        "AH_q,"
        "AH_rho_eq[kg/m3],"
        "AH_rho_q[kg/m3],"
        "PAH_eq,"
        "PAH_q,"
        "PAH_rho_eq[kg/m3],"
        "PAH_rho_q[kg/m3]"
    )

    np.savetxt(
        outpath,
        arr,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.6e",
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="number of cases to run")
    p.add_argument("--parallel", action="store_true", help="parallelize across cases")
    return p.parse_args()


def main():
    start_time = time.time()  # start total timer

    args = parse_args()
    paths.out_root()

    # classification
    ring_csv = Path("outputs") / "Classification" / "species_ring_classification.csv"
    if not ring_csv.exists():
        print("No species_ring_classification.csv found, generating ring plots and CSV once...")
        generate_ring_plots_and_csv(outdir="outputs", top_n=None)

    n_grid, co_grid, teq_grid = case.build_grids()
    cases = case.build_cases(n_grid, co_grid, teq_grid)

    print(f"Total cases available: {len(cases)}")
    print(f"args.limit = {args.limit}")

    # write master list once
    io_utils.save_cases_csv(paths.cases_csv_path(), cases)

    if args.limit is not None:
        cases = cases[: args.limit]

    print(f"Cases actually running: {len(cases)}")

    if not args.parallel:
        for i, c in enumerate(cases, 1):
            t0 = time.time()
            res = run_one_case(c, class_map_csv=str(ring_csv))
            dt = time.time() - t0
            print(f"[{i}/{len(cases)}] {res['label']} -> {res['summary']} ({dt:.1f}s)")
        total = time.time() - start_time
        msg = (
            f"Run completed in {total/60:.2f} minutes on "
            f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
        )
        print(msg)
        with open("outputs/runtime_log.txt", "a") as f:
            f.write(msg)
        return

    with ProcessPoolExecutor(max_workers=C.CASE_WORKERS) as ex:
        futs = [ex.submit(run_one_case, c, str(ring_csv)) for c in cases]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            print(f"[{i}/{len(cases)}] {res['label']} -> {res['summary']}")

    total = time.time() - start_time
    msg = (
        f"Run completed in {total/60:.2f} minutes on "
        f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
    )
    print(msg)
    with open("outputs/runtime_log.txt", "a") as f:
        f.write(msg)


if __name__ == "__main__":
    main()