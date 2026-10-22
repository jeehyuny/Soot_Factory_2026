# sootfactory/plots.py
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Sequence
import cantera as ct

from .timescale import find_quench_index


def _infer_species_from_stem(stem: str) -> str:
    """
    Infer species name from a filename stem.

    Examples:
      "CtoO_0.2_logM_0_Teq_350_P2(421)_profile" -> "P2(421)"
      "CH4_profile"                             -> "CH4"
    """
    if stem.endswith("_profile"):
        stem = stem[: -len("_profile")]
    # species is last chunk after underscore
    parts = stem.split("_")
    return parts[-1] if parts else stem


def plot_tp_timescales_mixing_multi(
    T_grid: Sequence[float],
    P_grid: Sequence[float],
    case_folder: Path | str,
    outfile: Path | str,
    title: str | None = None,
    PAH_eq: np.ndarray | None = None,
    AH_eq: np.ndarray | None = None,
    PAH_quench: np.ndarray | None = None,
    AH_quench: np.ndarray | None = None,
    rep_ah: str | None = None,
    rep_pah: str | None = None,
    PAH_mass_eq: np.ndarray | None = None,
    AH_mass_eq: np.ndarray | None = None,
    PAH_mass_quench: np.ndarray | None = None,
    AH_mass_quench: np.ndarray | None = None,
) -> Path:
    """
    Multi species plot.

    Makes a 1×3 figure:
      left   - TP profile (T vs P)
      middle - tau_mix (once) and tau_chem for each species
      right  - X_eq and X_quenched for each species

    Expects, in case_folder, files of the form:
      *_profile.csv
    with columns:
      index,T[K],P[Pa],MMW[g/mol],tau_mix[s],tau_chem[s],X_eq,X_quenched
    """
    case_folder = Path(case_folder)
    outfile = Path(outfile)

    # Find all profile CSVs
    profile_files = sorted(case_folder.glob("*_profile.csv"))
    if not profile_files:
        # nothing to plot
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.text(0.5, 0.5, "No profile CSVs found", ha="center", va="center")
        ax.axis("off")
        fig.savefig(outfile, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return outfile

    # Convert TP to bar
    P_bar_tp = np.asarray(P_grid) / 1e5
    T_tp     = np.asarray(T_grid)

    # Figure with shared y axis
    fig, (ax_tp, ax_tau, ax_x, ax_m) = plt.subplots(
        1, 4, figsize=(16.0, 5.0), sharey=True
    )

    # ---------- Left: TP profile ----------
    ax_tp.plot(T_tp, P_bar_tp, lw=1.8, color="k")
    ax_tp.set_xlabel("Temperature [K]")
    ax_tp.set_ylabel("Pressure [bar]")
    ax_tp.set_yscale("log")
    ymin = np.nanmin(P_bar_tp)
    ymax = np.nanmax(P_bar_tp)
    ax_tp.set_ylim(ymax, ymin)
    ax_tp.grid(True, which="both", alpha=0.3)

    # ---------- Use first profile as the base for P and tau_mix ----------
    base_data = np.loadtxt(profile_files[0], delimiter=",", skiprows=1)
    if base_data.ndim == 1:
        base_data = base_data[None, :]

    P_pa_prof  = base_data[:, 2]
    P_bar_prof = P_pa_prof / 1e5
    tau_mix    = base_data[:, 4]

    # tau_mix is species independent
    good_mix = np.isfinite(tau_mix) & (tau_mix > 0)
    if np.any(good_mix):
        ax_tau.plot(
            tau_mix[good_mix],
            P_bar_prof[good_mix],
            label=r"$\tau_{\mathrm{mix}}$",
            lw=1.5,
            color="k",
        )

    # Color cycle for species
    colors = plt.cm.tab10(np.linspace(0, 1, len(profile_files)))

    # ---------- Loop over all profile files (one per species) ----------
    for i, prof_csv in enumerate(profile_files):
        data = np.loadtxt(prof_csv, delimiter=",", skiprows=1)
        if data.ndim == 1:
            data = data[None, :]

        tau_chem = data[:, 5]
        X_eq     = data[:, 6]
        X_q      = data[:, 7]
        valid    = data[:, 8] > 0.5 

        good_chem = np.isfinite(tau_chem) & (tau_chem > 0)
        good_xeq  = np.isfinite(X_eq)     & (X_eq > 0)
        good_xq   = np.isfinite(X_q)      & (X_q > 0)

        col = colors[i]
        species = _infer_species_from_stem(prof_csv.stem)
        is_rep = (rep_ah is not None and species == rep_ah) or (
            rep_pah is not None and species == rep_pah
        )

        # choose styles
        marker_size = 3 if is_rep else 5
        line_width = 2.5 if is_rep else 1.5

        # tau_mix and P_pa_prof come from the first profile; they are species independent
        t_ch_eff    = np.where(valid, tau_chem, np.nan)
        tau_mix_eff = np.where(valid, tau_mix, np.inf)

        idx_q, Pq, tauq = find_quench_index(t_ch_eff, tau_mix_eff, P_pa_prof)

        if idx_q is not None and np.isfinite(Pq):
            Pq_bar = Pq / 1e5
            ax_tau.axhline(
                y=Pq_bar,
                color=col,
                linestyle="--",
                linewidth=1.0,
                alpha=0.6,
            )

        # Middle panel: tau_chem for this species
        if np.any(good_chem):
            ax_tau.plot(
                tau_chem[good_chem],
                P_bar_prof[good_chem],
                lw=0,
                marker="o",
                mfc="none" if not is_rep else col, 
                mec=col,
                ms=marker_size,
                label=rf"$\tau_{{\mathrm{{chem}},\,{species}}}$",
            )

        # Right panel: X_q and X_eq for this species
        if np.any(good_xq):
            ax_x.plot(
                X_q[good_xq],
                P_bar_prof[good_xq],
                lw=line_width,
                color=col,
                label=rf"${species}_{{\mathrm{{q}}}}$",
            )

        if np.any(good_xeq):
            ax_x.plot(
                X_eq[good_xeq],
                P_bar_prof[good_xeq],
                lw=line_width,
                ls=":",
                color=col,
                label=rf"${species}_{{\mathrm{{eq}}}}$",
            )

    # axis formatting: middle
    ax_tau.set_xscale("log")
    ax_tau.set_yscale("log")
    ax_tau.set_xlabel("Timescale [s]")
    ax_tau.grid(True, which="both", alpha=0.3)
    ax_tau.legend(loc="best", fontsize=10)

    # # Overlay PAH and AH equilibrium totals if provided
    # if PAH_eq is not None:
    #     PAH_eq = np.asarray(PAH_eq)
    #     if PAH_eq.size == P_bar_prof.size:
    #         good_pah = np.isfinite(PAH_eq) & (PAH_eq > 0)
    #         if np.any(good_pah):
    #             ax_x.plot(
    #                 PAH_eq[good_pah],
    #                 P_bar_prof[good_pah],
    #                 lw=3.0,
    #                 ls="-.",
    #                 color="k",
    #                 label=rf"PAH$_{{\mathrm{{eq}}}}$",
    #             )

    # if AH_eq is not None:
    #     AH_eq = np.asarray(AH_eq)
    #     if AH_eq.size == P_bar_prof.size:
    #         good_ah = np.isfinite(AH_eq) & (AH_eq > 0)
    #         if np.any(good_ah):
    #             ax_x.plot(
    #                 AH_eq[good_ah],
    #                 P_bar_prof[good_ah],
    #                 lw=3.0,
    #                 ls="-.",
    #                 color="gray",
    #                 label=rf"AH$_{{\mathrm{{eq}}}}$",
    #             )
    
    # Overlay PAH and AH quenched totals if provided
    if PAH_quench is not None:
        PAH_quench = np.asarray(PAH_quench)
        if PAH_quench.size == P_bar_prof.size:
            good_pah_q = np.isfinite(PAH_quench) & (PAH_quench > 0)
            if np.any(good_pah_q):
                ax_x.plot(
                    PAH_quench[good_pah_q],
                    P_bar_prof[good_pah_q],
                    lw=3.0,
                    ls="-.",
                    color="k",
                    label=rf"PAH$_{{\mathrm{{q}}}}$",
                )

    if AH_quench is not None:
        AH_quench = np.asarray(AH_quench)
        if AH_quench.size == P_bar_prof.size:
            good_ah_q = np.isfinite(AH_quench) & (AH_quench > 0)
            if np.any(good_ah_q):
                ax_x.plot(
                    AH_quench[good_ah_q],
                    P_bar_prof[good_ah_q],
                    lw=3.0,
                    ls="-.",
                    color="gray",
                    label=rf"AH$_{{\mathrm{{q}}}}$",
                )

    # axis formatting: right
    ax_x.set_xscale("log")
    ax_x.set_yscale("log")
    ax_x.set_xlabel("Mixing ratio")
    ax_x.grid(True, which="both", alpha=0.3)
    ax_x.legend(loc="best", fontsize=10)

    # ---------- NEW Panel 4: AH/PAH mass density (kg/m^3) ----------
    # Inputs PAH_mass_* and AH_mass_* are sum(X_i * MW_i) in g/mol == kg/kmol.
    # Convert to density using C = P/(R*T) [kmol/m^3], with R in J/(kmol K).
    T_prof = np.asarray(T_grid, float)
    P_pa = np.asarray(P_grid, float)
    C_kmol_m3 = P_pa / (ct.gas_constant * T_prof)

    def _to_rho(arr_mass: np.ndarray | None) -> np.ndarray | None:
        if arr_mass is None:
            return None
        arr_mass = np.asarray(arr_mass, float)
        if arr_mass.size != C_kmol_m3.size:
            return None
        return C_kmol_m3 * arr_mass  # kg/m^3

    PAH_rho_eq = _to_rho(PAH_mass_eq)
    AH_rho_eq = _to_rho(AH_mass_eq)
    PAH_rho_q = _to_rho(PAH_mass_quench)
    AH_rho_q = _to_rho(AH_mass_quench)

    if PAH_rho_q is not None:
        good = np.isfinite(PAH_rho_q) & (PAH_rho_q > 0)
        if np.any(good):
            ax_m.plot(
                PAH_rho_q[good],
                P_bar_prof[good],
                lw=3.0,
                ls="-.",
                color="k",
                label=r"PAH$_{\mathrm{q}}$",
            )

    if AH_rho_q is not None:
        good = np.isfinite(AH_rho_q) & (AH_rho_q > 0)
        if np.any(good):
            ax_m.plot(
                AH_rho_q[good],
                P_bar_prof[good],
                lw=3.0,
                ls="-.",
                color="gray",
                label=r"AH$_{\mathrm{q}}$",
            )

    if PAH_rho_eq is not None:
        good = np.isfinite(PAH_rho_eq) & (PAH_rho_eq > 0)
        if np.any(good):
            ax_m.plot(
                PAH_rho_eq[good],
                P_bar_prof[good],
                lw=2.5,
                ls=":",
                color="k",
                label=r"PAH$_{\mathrm{eq}}$",
            )

    if AH_rho_eq is not None:
        good = np.isfinite(AH_rho_eq) & (AH_rho_eq > 0)
        if np.any(good):
            ax_m.plot(
                AH_rho_eq[good],
                P_bar_prof[good],
                lw=2.5,
                ls=":",
                color="gray",
                label=r"AH$_{\mathrm{eq}}$",
            )

    ax_m.set_xscale("log")
    ax_m.set_yscale("log")
    ax_m.set_xlabel(r"Mass density [kg m$^{-3}$]")
    ax_m.grid(True, which="both", alpha=0.3)
    ax_m.legend(loc="best", fontsize=10)

    if title:
        fig.suptitle(title, fontsize=18)

    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return outfile
