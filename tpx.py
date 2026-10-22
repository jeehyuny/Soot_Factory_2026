from __future__ import annotations
from pathlib import Path
from typing import Sequence, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")   # prevents interactive windows
import matplotlib.pyplot as plt
from . import config as C
TP_BASE = C.TP_BASE

# ---------- file readers and path builders ----------
def load_tp_dat(tp_path: Path) -> Tuple[list[float], list[float]]:
    """
    Read a HELIOS-style TP file:
      line 1: header
      line 2: header
      subsequent lines: index  T[K]  P[dyn/cm^2] ...
    Returns T [K], P [Pa] with pressure increasing upward in the list
    """
    if not tp_path.exists():
        raise FileNotFoundError(f"TP file not found: {tp_path}")

    T_list: list[float] = []
    P_list: list[float] = []
    with open(tp_path, "r") as f:
        _ = f.readline()  # header 1
        _ = f.readline()  # header 2
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) < 3:
                continue
            T = float(cols[1])                 # K
            P_pa = 0.1 * float(cols[2])       # dyn/cm^2 -> Pa
            T_list.append(T)
            P_list.append(P_pa)

    # Ensure pressure is ascending
    if len(P_list) > 1 and P_list[0] > P_list[-1]:
        T_list.reverse()
        P_list.reverse()

    return T_list, P_list

def fmt_float(x: float) -> str:
    if float(x).is_integer():
        return f"{x:.1f}"
    return str(x)

def fmt_teq_folder(teq: float) -> str:
    return f"{int(round(teq))}"

def fmt_co_folder(co: float) -> str:
    return fmt_float(co)

def fmt_metal_folder(metal: float) -> str:
    return f"{metal:.1f}"

def folder_name_for(teq: float, co: float, metal: float) -> str:
    prefix = "soot_factory_varytint" if teq >= 700 else "soot_factory_consttint"
    return (
        f"{prefix}_teq_{fmt_teq_folder(teq)}"
        f"_c_to_o_{fmt_co_folder(co)}"
        f"_metallicity_{fmt_metal_folder(metal)}"
    )

def tp_file_for(teq: float, co: float, metal: float) -> Path:
    folder = TP_BASE / folder_name_for(teq, co, metal)
    return folder / f"{folder.name}_tp.dat"

# ---------- plotting ----------
def plot_tp(
    T: Sequence[float],
    P_pa: Sequence[float],
    *,
    show: bool = False,
    outfile: Path | str | None = None,
    title: str | None = None,
) -> Path | None:
    """
    Plot a TP profile with log-pressure axis. Saves to outfile if provided.
    Returns the output path if saved.
    """
    P_bar = np.asarray(P_pa) / 1e5
    T = np.asarray(T)

    fig, ax = plt.subplots(figsize=(4.5, 5.0))
    # Plot first or later; order doesn’t matter for inversion
    ax.plot(T, P_bar, lw=1.5, color="k")

    # Axis labels
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel("Pressure [bar]")

    # 1. Set log scale first
    ax.set_yscale("log")

    # 2. Then set limits (larger pressure at bottom)
    P_min, P_max = np.nanmin(P_bar), np.nanmax(P_bar)
    ax.set_ylim(P_max, P_min)   # big number first, small number second

    # 3. Finally invert so high pressure appears lower
    #ax.invert_yaxis()

    # 4. Grid and cosmetics
    ax.grid(True, which="both", alpha=0.3)
    if title:
        ax.set_title(title)

    outpath = None
    if outfile is not None:
        outpath = Path(outfile)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outpath, dpi=350, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return outpath

# ---------- convenience for your Case objects ----------
def tp_path_for_case(case) -> Path:
    """
    Accepts a Case with attributes: teq, cto, logM
    """
    return tp_file_for(case.teq, case.cto, case.logM)

def plot_tp_for_case(case, *, outdir: Path | str = "tp_plots", show: bool = False) -> Path:
    """
    Load and plot a case. File name is derived from case.label.
    """
    tp_path = tp_path_for_case(case)
    T, P = load_tp_dat(tp_path)
    outfile = Path(outdir) / f"TP_{case.label}.png"
    title = f"{case.label}"
    saved = plot_tp(T, P, show=show, outfile=outfile, title=title)
    if saved is None:
        raise RuntimeError("Unexpected: plot not saved")
    return saved