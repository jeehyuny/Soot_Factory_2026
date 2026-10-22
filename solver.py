from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Dict, Any, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import numpy as np
import cantera as ct

from .classification import build_class_map, build_class_map_from_csv
from . import config as C  # for C.SPECIES_DICT

from .timescale import (
    finite_diff_jacobian_X_multiplicative,
    tau_species_from_J,
    mixing_timescale_s,
    find_quench_index,
)

# -------------- configuration --------------

@dataclass
class SolveConfig:
    mech_path: str
    base_composition: str                  # composition string for gas.TPX
    target_species: list[str]
    Kzz_uniform_cm2_s: float
    g_surface: float
    f_eff: float
    P_target_bar: float                   # pressure at which to pick dominant AH/PAH species
    try_vcs_first: bool = True
    rel_step: float = 0.5                  # FD step for J
    abs_min: float = 1e-12
    scheme: str = "centered"
    max_workers: Optional[int] = None      # None -> os.cpu_count()
    outdir: str = "outputs"
    case_name: str = "case"
    fail_log_name: str = "equil_failures.csv"

# -------------- worker --------------
def _solve_layer(
    i: int,
    T: float,
    P: float,
    cfg: SolveConfig,
) -> Tuple[int, Dict[str, Any]]:
    gas = ct.Solution(cfg.mech_path)
    payload: Dict[str, Any] = {
        "ok": False, "T": T, "P": P, "MMW": np.nan,
        "Xeq": None, "tau_chem": {}, "mode_meta": {}, "tau_mix": np.inf,
        "fail_records": []
    }

    # warm start
    gas.TPX = T, P, cfg.base_composition

    # equilibrium attempt
    ok = False
    if cfg.try_vcs_first:
        try:
            gas.equilibrate("TP", solver="vcs", max_steps=6000, rtol=1e-8)
            ok = True
        except ct.CanteraError as e1:
            payload["fail_records"].append(("vcs", str(e1).strip()))
    if not ok:
        try:
            gas.equilibrate("TP", solver="gibbs", max_steps=8000, rtol=1e-7)
            ok = True
        except ct.CanteraError as e2:
            payload["fail_records"].append(("gibbs", str(e2).strip()))
            return i, payload

    payload["ok"] = True
    payload["MMW"] = float(gas.mean_molecular_weight)
    Xeq = gas.X.copy()
    payload["Xeq"] = Xeq

    # Jacobian and tau_chem
    try:
        J = finite_diff_jacobian_X_multiplicative(
            gas, Xeq, rel_step=cfg.rel_step, abs_min=cfg.abs_min, scheme=cfg.scheme
        )
        for sp in cfg.target_species:
            try:
                tau, info = tau_species_from_J(gas, J, sp)
            except Exception as e:
                tau, info = np.nan, {"error": str(e)}
            payload["tau_chem"][sp] = float(tau)
            payload["mode_meta"][sp] = info
    except Exception as e:
        for sp in cfg.target_species:
            payload["tau_chem"][sp] = np.nan
            payload["mode_meta"][sp] = {"error": f"J failure: {e}"}

    # mixing time at this level
    payload["tau_mix"] = float(
        mixing_timescale_s(T, cfg.Kzz_uniform_cm2_s, payload["MMW"], cfg.g_surface, cfg.f_eff)
    )
    return i, payload

# -------------- drivers --------------

def solve_layers_parallel(
    T_grid: Sequence[float],
    P_grid: Sequence[float],
    cfg: SolveConfig,
) -> Dict[str, Any]:
    T_grid = np.asarray(T_grid, float)
    P_grid = np.asarray(P_grid, float)
    nlay = T_grid.size

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fail_log_path = outdir / cfg.fail_log_name
    with fail_log_path.open("w") as lf:
        lf.write("case,layer,T[K],P[bar],solver,error\n")

    # resource hygiene when spawning many processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # allocate outputs
    probe_gas = ct.Solution(cfg.mech_path)
    MMW = np.full(nlay, np.nan)
    Xeq_all = np.full((nlay, probe_gas.n_species), np.nan)
    valid = np.zeros(nlay, dtype=bool)
    tau_mix = np.full(nlay, np.inf)
    tau_chem = {sp: np.full(nlay, np.nan) for sp in cfg.target_species}
    mode_meta = {sp: [None] * nlay for sp in cfg.target_species}

    with ProcessPoolExecutor(max_workers=cfg.max_workers) as ex:
        futs = []
        for i, (T, P) in enumerate(zip(T_grid, P_grid)):
            futs.append(ex.submit(_solve_layer, i, float(T), float(P), cfg))

        for fut in as_completed(futs):
            i, payload = fut.result()
            T, P = payload["T"], payload["P"]

            for solver_name, err in payload["fail_records"]:
                with fail_log_path.open("a") as lf:
                    lf.write(f"{cfg.case_name},{i},{T:.6f},{P/1e5:.8g},{solver_name},{err.replace(',', ';')}\n")

            if not payload["ok"]:
                continue

            valid[i] = True
            MMW[i] = payload["MMW"]
            Xeq_all[i, :] = payload["Xeq"]
            tau_mix[i] = payload["tau_mix"]
            for sp in cfg.target_species:
                tau_chem[sp][i] = payload["tau_chem"][sp]
                mode_meta[sp][i] = payload["mode_meta"][sp]

    # Check if failure log is empty (only has header)
    fail_log_path = outdir / cfg.fail_log_name
    if fail_log_path.exists():
        with fail_log_path.open("r") as f:
            lines = f.readlines()
        # Keep only if more than one line (header + at least one failure)
        if len(lines) <= 1:
            fail_log_path.unlink()  # delete empty log
            fail_log_path = None

    return {
        "MMW": MMW,
        "Xeq_all": Xeq_all,
        "valid": valid,
        "tau_mix": tau_mix,
        "tau_chem": tau_chem,
        "mode_meta": mode_meta,
        "fail_log": str(fail_log_path) if fail_log_path else None,
    }

# -------------- postprocessing and I/O --------------
def compute_pah_ah_eq_profiles(
    res: Dict[str, Any],
    mech_path: str,
    species_dict_path: str | None = None,
    class_map_csv: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute total PAH and AH equilibrium mixing ratios per layer, using:

      res["Xeq_all"]  shape (n_layers, n_species)
      Cantera gas species order from mech_path
      PAH/AH classification from species_dictionary.txt

    Returns (PAH_eq, AH_eq) of shape (n_layers,).

    Also Compute AH and PAH "mass-weighted" equilibrium profiles per layer:

        group_mass_eq(layer) = sum_{i in group} X_i(layer) * MW_i

    Units are [g/mol of bulk mixture], since X is mole fraction and MW is g/mol.

    Returns (PAH_mass_eq, AH_mass_eq) of shape (n_layers,).
    """
    Xeq_all = res["Xeq_all"]            # n_layers x n_species
    valid = res["valid"]                # which layers converged

    if class_map_csv is not None:
        class_map_all = build_class_map_from_csv(class_map_csv)
    else:
        if species_dict_path is None:
            species_dict_path = str(C.SPECIES_DICT)
        class_map_all = build_class_map(species_dict_path)

    gas = ct.Solution(mech_path)
    species_names = list(gas.species_names)
    mw = np.asarray(gas.molecular_weights, float)  # g/mol, length n_species

    # lists of indices for PAH and AH within this mechanism
    pah_idx = [i for i, s in enumerate(species_names) if class_map_all.get(s) == "PAH"]
    ah_idx  = [i for i, s in enumerate(species_names) if class_map_all.get(s) == "AH"]

    n_layers, n_species = Xeq_all.shape
    PAH_eq = np.zeros(n_layers, dtype=float)
    AH_eq  = np.zeros(n_layers, dtype=float)
    PAH_mass_eq = np.zeros(n_layers, dtype=float)
    AH_mass_eq  = np.zeros(n_layers, dtype=float)

    if pah_idx:
        # sum along species axis for those columns
        PAH_eq[:] = np.nansum(Xeq_all[:, pah_idx], axis=1)
        PAH_mass_eq[:] = np.nansum(Xeq_all[:, pah_idx] * mw[pah_idx][None, :], axis=1)
    if ah_idx:
        AH_eq[:]  = np.nansum(Xeq_all[:, ah_idx], axis=1)
        AH_mass_eq[:]  = np.nansum(Xeq_all[:, ah_idx]  * mw[ah_idx][None, :], axis=1)


    # optional: mask invalid layers as nan
    PAH_eq[~valid] = np.nan
    AH_eq[~valid] = np.nan
    PAH_mass_eq[~valid] = np.nan
    AH_mass_eq[~valid]  = np.nan

    return PAH_eq, AH_eq, PAH_mass_eq, AH_mass_eq

def mass_loading_to_density_kg_m3(T_grid, P_grid, mass_loading_g_per_mol):
    """
    mass_loading_g_per_mol: array of sum_i X_i MW_i in [g/mol mixture] == [kg/kmol mixture]
    returns rho in [kg/m^3]
    """
    if mass_loading_g_per_mol is None:
        return None
    T = np.asarray(T_grid, float)
    P = np.asarray(P_grid, float)
    m = np.asarray(mass_loading_g_per_mol, float)
    if m.size != T.size or m.size != P.size:
        return None
    C_kmol_m3 = P / (ct.gas_constant * T)  # kmol/m^3
    return C_kmol_m3 * m                  # kg/m^3

# find dominant AH and PAH species at targeted pressure
def pick_dominant_ah_pah_species(
    res: dict,
    mech_path: str,
    P_grid,
    cfg: SolveConfig,
    species_dict_path: str | None = None,
    class_map_csv: str | None = None,
) -> tuple[str | None, str | None]:
    """
    From an equilibrium run (res), pick the AH and PAH species
    that have the largest X_eq at P ~ P_target_bar.
    """
    Xeq_all = res["Xeq_all"]      # n_layers x n_species
    P_grid  = np.asarray(P_grid)
    P_target_bar = cfg.P_target_bar
    # classification
    if class_map_csv is not None:
        class_map_all = build_class_map_from_csv(class_map_csv)
    else:
        class_map_all = build_class_map(species_dict_path)

    gas = ct.Solution(mech_path)
    species_names = list(gas.species_names)

    ah_idx  = [i for i, s in enumerate(species_names) if class_map_all.get(s) == "AH"]
    pah_idx = [i for i, s in enumerate(species_names) if class_map_all.get(s) == "PAH"]

    # pick layer closest to P_target_bar
    P_target_pa = P_target_bar * 1e5
    logP        = np.log10(P_grid)
    j_layer     = int(np.argmin(np.abs(logP - np.log10(P_target_pa))))

    rep_ah  = None
    rep_pah = None

    if ah_idx:
        X_layer_ah = Xeq_all[j_layer, ah_idx]
        if np.any(np.isfinite(X_layer_ah)):
            imax = int(np.nanargmax(X_layer_ah))
            rep_ah = species_names[ah_idx[imax]]

    if pah_idx:
        X_layer_pah = Xeq_all[j_layer, pah_idx]
        if np.any(np.isfinite(X_layer_pah)):
            imax = int(np.nanargmax(X_layer_pah))
            rep_pah = species_names[pah_idx[imax]]

    return rep_ah, rep_pah

def build_group_quench_profile(
    group_eq: np.ndarray,
    res: Dict[str, Any],
    P_grid,
    rep_species_name: str | None,
) -> tuple[np.ndarray, Optional[int], Optional[float]]:
    """
    Construct a quenched profile for a group (AH or PAH).

    group_eq: equilibrium total (PAH_eq or AH_eq), shape (n_layers,)
    res:      result dict from solve_layers_parallel (here res_groups)
    P_grid:   pressure grid, shape (n_layers,)
    rep_species_name: species whose tau_chem defines the quench point
    """
    group_eq = np.asarray(group_eq, float)
    P_grid   = np.asarray(P_grid, float)

    valid   = res["valid"]
    tau_mix = res["tau_mix"]
    tau_chem = res["tau_chem"]

    group_q = group_eq.copy()

    if rep_species_name is None or rep_species_name not in tau_chem:
        return group_q, None, None

    t_ch = np.asarray(tau_chem[rep_species_name], float)

    # clean arrays for quench search
    t_ch_eff    = np.where(valid, t_ch, np.nan)
    tau_mix_eff = np.where(valid, tau_mix, np.inf)

    idx_q, Pq, tauq = find_quench_index(t_ch_eff, tau_mix_eff, P_grid)

    if idx_q is not None and np.isfinite(Pq):
        above = P_grid < Pq
        group_q[above] = group_eq[idx_q]

    return group_q, idx_q, Pq

def compute_quench_and_write(
    T_grid: Sequence[float],
    P_grid: Sequence[float],
    res: Dict[str, Any],
    cfg: SolveConfig,
) -> str:
    T_grid = np.asarray(T_grid, float)
    P_grid = np.asarray(P_grid, float)

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    MMW = res["MMW"]
    Xeq_all = res["Xeq_all"]
    tau_mix = res["tau_mix"]
    tau_chem = res["tau_chem"]
    valid = res["valid"]

    summary_rows = []
    gas_probe = ct.Solution(cfg.mech_path)

    for sp in cfg.target_species:
        k = gas_probe.species_index(sp)
        x_eq = Xeq_all[:, k]
        t_ch = tau_chem[sp]

        # invalid layers are ignored by find_quench_index if you mask them out
        t_ch_eff = np.where(valid, t_ch, np.nan)
        tau_mix_eff = np.where(valid, tau_mix, np.inf)

        idx_q, Pq, tauq = find_quench_index(t_ch_eff, tau_mix_eff, P_grid)

        x_quench = x_eq.copy()
        note = "No crossing"
        if idx_q is not None:
            above = P_grid < Pq
            xq_val = x_eq[idx_q]
            x_quench[above] = xq_val
            note = f"Quench P={Pq:.3e} Pa (idx {idx_q}), tau~{tauq:.3e} s"

        # write per species profile
        arr = np.column_stack([
            np.arange(T_grid.size),
            T_grid,
            P_grid,
            MMW,
            tau_mix_eff,
            t_ch_eff,
            x_eq,
            x_quench,
            valid.astype(int),
        ])
        hdr = "index,T[K],P[Pa],MMW[g/mol],tau_mix[s],tau_chem[s],X_eq,X_quenched,valid"
        fpath = outdir / f"{cfg.case_name}_{sp}_profile.csv"
        np.savetxt(fpath, arr, delimiter=",", header=hdr, comments="", fmt="%.8e")

        summary_rows.append([
            sp,
            idx_q if idx_q is not None else -1,
            Pq if Pq is not None else np.nan,
            tauq if tauq is not None else np.nan,
            note,
        ])

    # summary CSV
    summary_path = outdir / f"{cfg.case_name}_quench_summary.csv"
    hdr = "species,idx_quench,P_quench[Pa],tau_quench[s],note"
    np.savetxt(summary_path, np.array(summary_rows, dtype=object), delimiter=",", header=hdr, comments="", fmt="%s")

    return str(summary_path)
