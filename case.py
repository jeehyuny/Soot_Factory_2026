from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from math import pow
import csv
from pathlib import Path
from .config import ELEMENT_SPECIES  # adjust import path if needed

# ---------- constants ----------
logH  = 12.000
logHe = 10.924
logC  = 8.470
logN  = 7.850
logO  = 8.730
logS  = 7.150

H0_FIXED  = pow(10.0, logH - 12.0)   # = 1.0
He0_FIXED = pow(10.0, logHe - 12.0)  # ~ 0.0832

# ---------- formatting helpers ----------
def fmt_ratio(r: float) -> str:
    """Format C/O like '0.55' -> '0.55' without trailing zeros."""
    return f"{r:.2f}".rstrip("0").rstrip(".")

def fmt_logM(n: float) -> str:
    """Format logM like 0, 0.5, 1, 1.5."""
    return f"{n:g}"

def fmt_teq(t: float | int) -> str:
    """Format Teq like 350, 400, 500."""
    return f"{t:g}"

# ---------- core calculation ----------
@dataclass(frozen=True)
class Case:
    label: str               # e.g. "CtoO_0.55_logM_0.5_Teq_400"
    comp: str                # formatted composition string
    logM: float
    cto: float
    teq: int

def compute_case(n: float, r: float, t: int) -> Case:
    """
    Build one case given log-metallicity n, C/O ratio r, and Teq t.
    Keeps C+O constant from solar-with-metallicity, imposes C/O=r, normalizes all.
    """
    # base, pre-redistribution
    H  = H0_FIXED
    He = He0_FIXED
    Cb = pow(10.0, logC + n - 12.0)
    Nb = pow(10.0, logN + n - 12.0)
    Ob = pow(10.0, logO + n - 12.0)
    Sb = pow(10.0, logS + n - 12.0)

    # impose C/O = r while holding C+O fixed
    COsum = Cb + Ob
    C1 = COsum * r / (1.0 + r)
    O1 = COsum * 1.0 / (1.0 + r)

    # normalize
    tot = H + He + C1 + Nb + O1 + Sb
    Hn, Hen, Cn, Nn, On, Sn = (H/tot, He/tot, C1/tot, Nb/tot, O1/tot, Sb/tot)

    label = f"CtoO_{fmt_ratio(r)}_logM_{fmt_logM(n)}_Teq_{fmt_teq(t)}"
    
    # Pull labels from config instead of hardcoding
    c_lbl  = ELEMENT_SPECIES["C"]
    h_lbl  = ELEMENT_SPECIES["H"]
    o_lbl  = ELEMENT_SPECIES["O"]
    n_lbl  = ELEMENT_SPECIES["N"]
    s_lbl  = ELEMENT_SPECIES["S"]
    he_lbl = ELEMENT_SPECIES["He"]

    comp  = (
        f"{c_lbl}: {Cn:.6f}, "
        f"{h_lbl}: {Hn:.6f}, "
        f"{o_lbl}: {On:.6f}, "
        f"{n_lbl}: {Nn:.6f}, "
        f"{s_lbl}: {Sn:.6f}, "
        f"{he_lbl}: {Hen:.6f}"
    )
    return Case(label, comp, float(n), float(r), int(t))

# ---------- grid builders ----------
def build_grids() -> tuple[list[float], list[float], list[int]]:
    """
    Reproduce your original grids.
    n_grid: 0 to 4 in steps of 0.5
    co_grid: fixed list
    teq_grid: 350 plus 400..1200 step 100
    """
    #n_grid  = [round(x, 2) for x in np.arange(0, 4.01, 0.50)]
    n_grid  = [2.5, 3.0] # Targeted logM only
    #co_grid = [0.2, 0.55, 1.0, 2.5]
    co_grid = [0.2, 0.55]  # Targeted C/O only
    #teq_grid = [350] + [int(x) for x in np.arange(400, 1201, 100)]
    teq_grid = [700] # Targeted Teq only
    return n_grid, co_grid, teq_grid

def build_cases(n_grid: list[float], co_grid: list[float], teq_grid: list[int]) -> list[Case]:
    """Cartesian product in the order: r, n, t to match your original loop."""
    return [compute_case(n, r, t) for r in co_grid for n in n_grid for t in teq_grid]

def save_cases_csv(cases, filename="cases.csv", outdir="outputs"):
    """Write all cases to a CSV file inside an output folder."""
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)

    # join folder + filename
    outfile = outdir_path / filename

    with outfile.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "composition", "logM", "CtoO", "Teq"])
        for c in cases:
            writer.writerow([c.label, c.comp, c.logM, c.cto, c.teq])

    print(f"Wrote {len(cases)} cases to {outfile.resolve()}")
