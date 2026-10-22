from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Sequence, Optional
import numpy as np
import cantera as ct
from scipy.linalg import eig

# --------- low-level helpers ---------
def _rhs_dXdt(gas: ct.Solution) -> np.ndarray:
    """
    Return dX/dt for all species at the current gas state.
    Uses net production rates and converts to mole-fraction time rate.
    """
    T, P = gas.TP
    c_tot = P / (ct.gas_constant * T)  # kmol m^-3
    # omega [kmol m^-3 s^-1] -> dX/dt = omega / c_tot
    return gas.net_production_rates / c_tot

def _normalize_clip(x: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    """Clip to nonnegative floor and renormalize to sum 1."""
    y = np.clip(x, floor, None)
    s = y.sum()
    return y / s if s > 0 else np.full_like(y, 1.0 / y.size)

# --------- Jacobian (finite diff in X space) ---------
def finite_diff_jacobian_X_multiplicative(
    gas: ct.Solution,
    X_eq: Sequence[float],
    rel_step: float = 0.5,
    abs_min: float = 1e-12,
    scheme: str = "centered",
) -> np.ndarray:
    """
    Finite-difference Jacobian of dX/dt with respect to X.
    Per-species multiplicative perturbations with additive fallback for trace species.

    scheme: "centered" or "forward"
    """
    if scheme not in {"centered", "forward"}:
        raise ValueError("scheme must be 'centered' or 'forward'")

    nsp = gas.n_species
    J = np.zeros((nsp, nsp))
    T, P = gas.TP
    X_eq = np.asarray(X_eq, dtype=float)
    gas.TPX = T, P, X_eq

    f0 = None
    if scheme == "forward":
        f0 = _rhs_dXdt(gas)

    for j in range(nsp):
        Xj = float(X_eq[j])
        if Xj > 10.0 * abs_min:
            eta = rel_step
            if scheme == "centered":
                xp = X_eq.copy()
                xm = X_eq.copy()
                xp[j] = Xj * (1.0 + eta)
                xm[j] = max(Xj * (1.0 - eta), 1e-30)
                xp = _normalize_clip(xp)
                xm = _normalize_clip(xm)

                gas.TPX = T, P, xp
                fp = _rhs_dXdt(gas)
                gas.TPX = T, P, xm
                fm = _rhs_dXdt(gas)

                dj = max(Xj * eta, abs_min)
                J[:, j] = (fp - fm) / (2.0 * dj)
            else:
                xp = X_eq.copy()
                xp[j] = Xj * (1.0 + eta)
                xp = _normalize_clip(xp)
                gas.TPX = T, P, xp
                fp = _rhs_dXdt(gas)

                dj = max(Xj * eta, abs_min)
                J[:, j] = (fp - f0) / dj
        else:
            # additive fallback
            dj = max(rel_step * Xj, abs_min)
            if scheme == "centered":
                xp = X_eq.copy()
                xm = X_eq.copy()
                xp[j] += dj
                xm[j] -= dj
                xp = _normalize_clip(xp)
                xm = _normalize_clip(xm)

                gas.TPX = T, P, xp
                fp = _rhs_dXdt(gas)
                gas.TPX = T, P, xm
                fm = _rhs_dXdt(gas)

                J[:, j] = (fp - fm) / (2.0 * dj)
            else:
                xp = X_eq.copy()
                xp[j] += dj
                xp = _normalize_clip(xp)

                gas.TPX = T, P, xp
                fp = _rhs_dXdt(gas)

                J[:, j] = (fp - f0) / dj

    gas.TPX = T, P, X_eq
    return J

# --------- eigen stuff and species timescale ---------
def eigendecompose_simple(J: np.ndarray):
    """
    Return eigenvalues and left/right eigenvectors.
    w: eigenvalues
    VR: right eigenvectors (columns)
    VL: left eigenvectors (rows of VL^H)
    """
    w, VL, VR = eig(J, left=True, right=True)
    return w, VR, VL

def tau_species_from_J(
    gas: ct.Solution, J: np.ndarray, species_name: str
) -> tuple[float, dict]:
    """
    Pick the decaying mode most aligned with the target species row
    in the left-eigenvector basis and return its timescale.
    """
    k_sp = gas.species_index(species_name)
    eigvals, VR, VL = eigendecompose_simple(J)
    re = np.real(eigvals)
    decaying = re < 0.0
    if not np.any(decaying):
        return float("inf"), {"reason": "no decaying eigenvalues", "idx_mode": None}

    weights = np.abs(VL[k_sp, :]) # I am using left eigenvectors for left projection at target species row: how species perturbation projects onto each mode
    cand = np.where(decaying)[0]
    best = int(cand[np.argmax(weights[cand])])
    lam = eigvals[best]
    tau = -1.0 / float(np.real(lam)) if np.real(lam) < 0 else float("inf")
    info = {
        "lambda_dom": complex(lam),
        "weight_target": float(weights[best]),
        "idx_mode": best,
    }
    return tau, info

# --------- mixing and quench utilities ---------
def scale_height_m(T: Sequence[float] | float, mmw_g_per_mol: float | Sequence[float], g: float):
    """
    Scale height H = R*T / (mu*g). The unit of scale height is in meters.
    mu is mean molecular weight in kg/kmol (g/mol), as Cantera uses. 
    Cantera's gas constant is 8314.4621 J/(kmol K); mu is in kg/kmol
    """
    mu = np.asarray(mmw_g_per_mol, float)
    T = np.asarray(T, float)
    return (ct.gas_constant * T) / (mu * g)

def mixing_timescale_s(
    T: Sequence[float] | float,
    Kzz_cm2_s: Sequence[float] | float,
    mmw_g_per_mol: float | Sequence[float],
    g: float,
    f_eff: float,
):
    """
    t_mix = (f_eff * H)^2 / Kzz, with H from scale height.
    Kzz supplied in cm^2/s, converted to m^2/s.
    """
    H = scale_height_m(T, mmw_g_per_mol, g)  # [m]
    L = f_eff * H # [m]
    Kzz = np.asarray(Kzz_cm2_s, float) * 1e-4  # [m^2/s]
    t_mix = (L * L) / Kzz # [s]
    bad = ~(Kzz > 0)
    if np.any(bad):
        t_mix = np.where(bad, np.inf, t_mix)
    return t_mix

# def find_quench_index(t_chem, t_mix, P):
#     """
#     Find deepest crossing where t_chem equals t_mix.
#     Interpolates in log space. Returns (idx_q, Pq, tauq).
#     """
#     t_chem = np.asarray(t_chem, float)
#     t_mix = np.asarray(t_mix, float)
#     P = np.asarray(P, float)

#     ok = np.isfinite(t_chem) & np.isfinite(t_mix) & (t_chem > 0) & (t_mix > 0)
#     if not np.any(ok):
#         return None, None, None

#     idx = np.arange(P.size)
#     order = np.argsort(P)[::-1]  # high -> low pressure
#     P_s, tchem_s, tmix_s, idx_s = P[order], t_chem[order], t_mix[order], idx[order]

#     s = np.log10(tchem_s) - np.log10(tmix_s)
#     crosses = [i for i in range(len(s) - 1) if (s[i] == 0.0) or (s[i] * s[i + 1] < 0)]
#     if not crosses:
#         return None, None, None

#     i = crosses[0]
#     # interpolate in log space
#     x1, x2 = np.log10(tchem_s[i]), np.log10(tchem_s[i + 1])
#     y1, y2 = np.log10(tmix_s[i]), np.log10(tmix_s[i + 1])
#     p1, p2 = np.log10(P_s[i]), np.log10(P_s[i + 1])
#     denom = (x1 - y1) - (x2 - y2)
#     if denom == 0:
#         w = 0.0
#     else:
#         w = (x1 - y1) / denom
#         w = min(max(w, 0.0), 1.0)

#     logPq = (1 - w) * p1 + w * p2
#     logtch = (1 - w) * x1 + w * x2
#     logtmx = (1 - w) * y1 + w * y2

#     Pq = 10 ** logPq
#     tauq = 10 ** (0.5 * (logtch + logtmx))
#     idx_q = int(idx_s[i] if w < 0.5 else idx_s[i + 1])
#     return idx_q, float(Pq), float(tauq)

def find_quench_index(t_chem, t_mix, P):
    """
    Find the deepest layer where t_chem >= t_mix.

    Returns:
      idx_q : index in the original arrays
      Pq    : pressure at that layer
      tauq  : geometric mean of t_chem and t_mix at that layer
    """
    t_chem = np.asarray(t_chem, float)
    t_mix  = np.asarray(t_mix, float)
    P      = np.asarray(P, float)

    ok = np.isfinite(t_chem) & np.isfinite(t_mix) & (t_chem > 0) & (t_mix > 0)
    if not np.any(ok):
        return None, None, None

    # sort high -> low pressure
    idx_all = np.arange(P.size)
    order   = np.argsort(P)[::-1]
    P_s     = P[order]
    tchem_s = t_chem[order]
    tmix_s  = t_mix[order]
    ok_s    = ok[order]
    idx_s   = idx_all[order]

    # condition for quench: t_chem >= t_mix
    cond = ok_s & (tchem_s >= tmix_s)
    if not np.any(cond):
        return None, None, None

    # first True in this sorted list is the deepest layer satisfying the condition
    j = np.where(cond)[0][0]

    idx_q = int(idx_s[j])
    Pq    = float(P_s[j])
    # you can also choose tchem_s[j] or tmix_s[j] here if you prefer
    tauq  = float(np.sqrt(tchem_s[j] * tmix_s[j]))

    return idx_q, Pq, tauq
