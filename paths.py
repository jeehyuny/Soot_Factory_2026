from pathlib import Path
from . import config as C

def out_root() -> Path:
    p = Path(C.OUTDIR_ROOT)
    p.mkdir(parents=True, exist_ok=True)
    return p

def case_dir(label: str) -> Path:
    p = out_root() / label
    p.mkdir(parents=True, exist_ok=True)
    return p

def tp_plot_dir(label: str) -> Path:
    p = case_dir(label) / C.TP_PLOTS_DIRNAME
    p.mkdir(parents=True, exist_ok=True)
    return p

def fail_log_path(label: str) -> Path:
    return case_dir(label) / "equil_failures.csv"

def cases_csv_path() -> Path:
    return out_root() / "cases.csv"