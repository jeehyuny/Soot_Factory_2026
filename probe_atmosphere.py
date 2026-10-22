import numpy as np
from pathlib import Path
from . import config as C

PROBING_P_BAR = 1e-3
PROBING_P_PA  = PROBING_P_BAR * 1e5
kzz_str = "{:.0e}".format(C.KZZ_UNIFORM_CM2_S).replace("+", "")

def vmr_near_probing_pressure(P_pa, X_q):
    """
    Return X_q at the layer whose pressure is closest to PROBING_P_PA.
    """
    P_pa = np.asarray(P_pa, float)
    X_q  = np.asarray(X_q, float)

    # Handle scalar vs array cases robustly
    if P_pa.ndim == 0 and X_q.ndim == 0:
        # both scalars
        return float(X_q)

    if P_pa.ndim == 0 and X_q.ndim > 0:
        # single pressure value for many X: broadcast pressure
        P_pa = np.full_like(X_q, P_pa)
    elif X_q.ndim == 0 and P_pa.ndim > 0:
        # single X for many pressures: broadcast X
        X_q = np.full_like(P_pa, X_q)

    # Now both are arrays with the same shape or broadcastable
    try:
        P_pa, X_q = np.broadcast_arrays(P_pa, X_q)
    except ValueError:
        # shapes incompatible
        return np.nan

    mask = np.isfinite(P_pa) & np.isfinite(X_q)
    if not np.any(mask):
        return np.nan

    P_valid = P_pa[mask]
    X_valid = X_q[mask]

    idx = np.argmin(np.abs(P_valid - PROBING_P_PA))
    return float(X_valid[idx])


def species_profile_vmr(case_folder: Path, case_label: str, species_stem: str):
    """
    Example filename: <case>_<species>_profile.csv
    Reads quenched VMR at the layer closest to 1 mbar.
    """
    f = case_folder / f"{case_label}_{species_stem}_profile.csv"
    if not f.exists():
        return np.nan

    arr = np.loadtxt(f, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr[None, :]
    P_pa = arr[:, 2]   # pressure in Pa
    X_q  = arr[:, 7]   # X_quenched
    return vmr_near_probing_pressure(P_pa, X_q)


def append_log_row(c, case_folder: Path, P_grid, AH_q, PAH_q, AH_rho_q, PAH_rho_q):
    """
    Append one line for this case to a soot_precursors log file.
    """
    out = Path("outputs") / f"soot_precursors_Kzz_{kzz_str}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Write header once
    if not out.exists():
        header = (
            "C/O [M/H] Teq  "
            + "  ".join(sp + "_probe" for sp in C.TARGET_SPECIES)
            + "  AH_probe  PAH_probe AH_rho_probe  PAH_rho_probe \n"
        )
        out.write_text(header)

    # Species in TARGET_SPECIES
    vmrs_small = [
        species_profile_vmr(case_folder, c.label, sp)
        for sp in C.TARGET_SPECIES
    ]

    # AH / PAH groups
    ah  = vmr_near_probing_pressure(P_grid, AH_q)  if AH_q  is not None else np.nan
    pah = vmr_near_probing_pressure(P_grid, PAH_q) if PAH_q is not None else np.nan
    ah_rho  = vmr_near_probing_pressure(P_grid, AH_rho_q)  if AH_rho_q  is not None else np.nan
    pah_rho = vmr_near_probing_pressure(P_grid, PAH_rho_q) if PAH_rho_q is not None else np.nan 

    row = (
        f"{c.cto:.6e} {c.logM:.6e} {float(c.teq):.6e} "
        + " ".join(f"{v:.6e}" for v in vmrs_small)
        + f" {ah:.6e} {pah:.6e} {ah_rho:.6e} {pah_rho:.6e}\n"
    )

    with out.open("a") as f:
        f.write(row)
