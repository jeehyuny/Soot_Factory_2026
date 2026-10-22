from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
from rdkit.Chem import Draw

from . import config as C
from .classification import classify_species_with_mols


# --------------------------- 1) Top N per class ---------------------------

def pick_top_smallest(
    df: pd.DataFrame, n: int | None = 100
) -> Dict[str, pd.DataFrame]:
    """
    For each class, pick top n species with smallest molecular weight.
    If n is None, return all species in each class.
    """
    out: Dict[str, pd.DataFrame] = {}
    for cls, sub in df.groupby("class", sort=False):
        sub_sorted = sub.sort_values(
            by=["mol_wt", "heavy_atom_count", "species"],
            ascending=[True, True, True],
        )
        if n is not None:
            sub_sorted = sub_sorted.head(n)
        out[cls] = sub_sorted.reset_index(drop=True)
    return out

# --------------------------- 2) SVG helper ---------------------------

def _save_svg(svg_obj, filepath_svg: Path):
    """
    Save an RDKit SVG object or string to a file.
    """
    if svg_obj is None:
        return
    if hasattr(svg_obj, "data"):
        svg_data = svg_obj.data
    else:
        svg_data = str(svg_obj)
    filepath_svg.write_text(svg_data, encoding="utf-8")


# --------------------------- 3) Draw grid ---------------------------

def draw_grid_to_svg(
    df_sub: pd.DataFrame,
    outfile_svg: Path,
    ncols: int = 10,
):
    """
    Draw a grid of molecules with C/N ring atoms highlighted and save to SVG.
    """
    if df_sub is None or df_sub.empty:
        return

    mols = list(df_sub["mol"])
    legends = [
        f"{row.species}\n(MW={row.mol_wt:.1f}, heavy={row.heavy_atom_count}, C/N rings={row.cn_ring_count})"
        for row in df_sub.itertuples()
    ]

    # Highlight atoms that belong to any C/N only ring
    highlight_atom_lists = []
    for row in df_sub.itertuples():
        atoms = set()
        for ring in row.cn_rings:
            atoms.update(ring)
        highlight_atom_lists.append(list(atoms))

    img_svg = Draw.MolsToGridImage(
        mols,
        molsPerRow=ncols,
        legends=legends,
        highlightAtomLists=highlight_atom_lists,
        useSVG=True,
    )
    _save_svg(img_svg, outfile_svg)


# --------------------------- 4) Main driver ---------------------------

def generate_ring_plots_and_csv(
    species_file: str | None = None,
    outdir: str | Path = "outputs",
    top_n: int = 100,
) -> str:
    """
    Run classification once and generate:

      species_ring_classification.csv
      PAH_topN.svg
      AH_topN.svg
      NoRing_topN.svg

    Returns the path to the CSV file.
    """
    if species_file is None:
        species_file = C.SPECIES_DICT

    outdir = Path(outdir) / "Classification"
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) classify and keep mols plus ring info
    df_all = classify_species_with_mols(species_file)

    # 2) save CSV without heavy columns
    csv_path = outdir / "species_ring_classification.csv"
    df_all.drop(columns=["mol", "cn_rings"]).to_csv(csv_path, index=False)

    # 3) pick top N per class
    selections = pick_top_smallest(df_all, n=top_n)

    # 4) draw grids
    if "PAH" in selections:
        draw_grid_to_svg(
            selections["PAH"],
            outdir / f"PAH_top{top_n}.svg",
            ncols=10,
        )
    if "AH" in selections:
        draw_grid_to_svg(
            selections["AH"],
            outdir / f"AH_top{top_n}.svg",
            ncols=10,
        )
    if "noring" in selections:
        draw_grid_to_svg(
            selections["noring"],
            outdir / f"NoRing_top{top_n}.svg",
            ncols=10,
        )

    return str(csv_path)


if __name__ == "__main__":
    csv_path = generate_ring_plots_and_csv()
    print(f"Species classification CSV written to: {csv_path}")
