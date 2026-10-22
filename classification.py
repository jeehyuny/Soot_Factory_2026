from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Dict, Set
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdmolops, Descriptors
from rdkit.Chem.rdchem import BondType

# -------------------------------------------------------------------
# 1) Parse species_dictionary adjacency blocks
# -------------------------------------------------------------------

def iter_species_blocks(file_path: str):
    """
    Yield (species_name, block_lines) for each species adjacency block
    in an RMG style species_dictionary.txt file.

    Each block has a first line with the species name, followed by
    adjacency lines, then a blank line.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        species_name = None
        block: List[str] = []
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                if species_name is not None:
                    yield species_name, block
                species_name, block = None, []
                continue
            if species_name is None:
                species_name = line.split()[0]
            else:
                block.append(line)
        if species_name is not None:
            yield species_name, block


ATOM_RE = re.compile(r"^\s*(\d+)\s+([A-Za-z]+)\b(.*)$")
BOND_RE = re.compile(r"\{(\d+)\s*,\s*([SDTB])\}")

def parse_block(block: List[str]):
    """
    Parse an adjacency block into:
      elements: atom index -> element symbol
      graph: atom index -> set of neighbor indices
      bond_orders_by_pair: frozenset({i, j}) -> bond order char in {S, D, T, B}
    """
    elements: Dict[int, str] = {}
    graph: Dict[int, Set[int]] = {}
    bond_orders_by_pair: Dict[frozenset, str] = {}

    # Ranking so that B > T > D > S if multiple bond specs appear
    rank = {"B": 3, "T": 2, "D": 1, "S": 0}

    for line in block:
        m = ATOM_RE.match(line.strip())
        if not m:
            continue
        i = int(m.group(1))
        elem = m.group(2)
        tail = m.group(3)

        elements[i] = elem
        graph.setdefault(i, set())

        for j_str, order_char in BOND_RE.findall(tail):
            j = int(j_str)
            graph.setdefault(j, set())
            graph[i].add(j)
            graph[j].add(i)

            key = frozenset({i, j})
            if key not in bond_orders_by_pair or rank[order_char] > rank[bond_orders_by_pair[key]]:
                bond_orders_by_pair[key] = order_char

    return elements, graph, bond_orders_by_pair

# -------------------------------------------------------------------
# 2) Build RDKit Mol from adjacency info
# -------------------------------------------------------------------

def build_rdkit_mol(
    elements: Dict[int, str],
    graph: Dict[int, Set[int]],
    bond_orders_by_pair: Dict[frozenset, str],
):
    """
    Convert adjacency graph into an RDKit molecule.

    Bond type mapping:
      S -> SINGLE
      D -> DOUBLE
      T -> TRIPLE
      B -> AROMATIC
    """
    em = Chem.EditableMol(Chem.RWMol())
    idx_map: Dict[int, int] = {}

    # add atoms
    for i in sorted(elements.keys()):
        sym = elements[i]
        try:
            atom = Chem.Atom(sym)
        except Exception:
            return None
        idx_map[i] = em.AddAtom(atom)

    # add bonds
    for pair, order_char in bond_orders_by_pair.items():
        i, j = sorted(list(pair))
        if i not in idx_map or j not in idx_map:
            continue

        if order_char == "S":
            btype = BondType.SINGLE
        elif order_char == "D":
            btype = BondType.DOUBLE
        elif order_char == "T":
            btype = BondType.TRIPLE
        elif order_char == "B":
            btype = BondType.AROMATIC
            # mark atoms as aromatic-like as a hint
            for k in (i, j):
                try:
                    em.GetMol().GetAtomWithIdx(idx_map[k]).SetIsAromatic(True)
                except Exception:
                    pass
        else:
            btype = BondType.SINGLE

        bidx = em.AddBond(idx_map[i], idx_map[j], btype)
        if order_char == "B":
            try:
                em.GetMol().GetBondWithIdx(bidx).SetIsAromatic(True)
            except Exception:
                pass

    mol = em.GetMol()

    # sanitize and set ring and aromaticity info
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=(
                Chem.SanitizeFlags.SANITIZE_PROPERTIES
                | Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
            ),
        )
    except Exception:
        # fallback ring perception if sanitize partially fails
        try:
            Chem.GetSymmSSSR(mol)
        except Exception:
            try:
                rdmolops.FastFindRings(mol)
            except Exception:
                pass

    # 2D coordinates for nicer drawings
    try:
        rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass

    return mol

def block_to_mol(block: List[str]):
    elements, graph, bond_orders_by_pair = parse_block(block)
    return build_rdkit_mol(elements, graph, bond_orders_by_pair)

# -------------------------------------------------------------------
# 3) C/N only ring detection
# -------------------------------------------------------------------

CN_OK = {"C", "N"}

def ensure_ringinfo(mol):
    """
    Ensure ring info is available on the RDKit mol.
    """
    try:
        Chem.GetSymmSSSR(mol)
    except Exception:
        try:
            rdmolops.FastFindRings(mol)
        except Exception:
            return

def cn_only_ring_atom_indices(mol) -> List[List[int]]:
    """
    Return a list of rings where every atom is C or N.

    Each ring is a list of atom indices.
    """
    ensure_ringinfo(mol)
    rings: List[List[int]] = []
    try:
        for ring in mol.GetRingInfo().AtomRings():
            if all(mol.GetAtomWithIdx(i).GetSymbol() in CN_OK for i in ring):
                rings.append(list(ring))
    except Exception:
        pass
    return rings

# -------------------------------------------------------------------
# 4) Public classification APIs
# -------------------------------------------------------------------

def classify_species_with_mols(species_file: str) -> pd.DataFrame:
    """
    Parse the adjacency file and classify each species.

    Returns a DataFrame with columns:
      - species
      - cn_ring_count
      - heavy_atom_count
      - mol_wt
      - class        ("PAH", "AH", "noring")
      - mol          (RDKit Mol object)
      - cn_rings     (list of C/N only rings, each a list of atom indices)

    Rules:
      cn_ring_count >= 2  -> "PAH"
      cn_ring_count == 1  -> "AH"
      cn_ring_count == 0  -> "noring"
    """
    rows = []

    for name, block in iter_species_blocks(species_file):
        mol = block_to_mol(block)
        if mol is None:
            continue

        cn_rings = cn_only_ring_atom_indices(mol)
        cn_ring_count = len(cn_rings)
        heavy_atom_count = sum(1 for a in mol.GetAtoms() if a.GetSymbol() != "H")
        mol_wt = Descriptors.MolWt(mol)

        if cn_ring_count >= 2:
            cls = "PAH"
        elif cn_ring_count == 1:
            cls = "AH"
        else:
            cls = "noring"

        rows.append(
            {
                "species": name,
                "cn_ring_count": cn_ring_count,
                "heavy_atom_count": heavy_atom_count,
                "mol_wt": mol_wt,
                "class": cls,
                "mol": mol,
                "cn_rings": cn_rings,
            }
        )

    return pd.DataFrame(rows)

def classify_species(species_file: str) -> pd.DataFrame:
    """
    Lightweight version of classify_species_with_mols.

    Same classification, but drops the heavy columns "mol" and "cn_rings".
    """
    df_full = classify_species_with_mols(species_file)
    return df_full.drop(columns=["mol", "cn_rings"])

@lru_cache()
def build_class_map(species_file: str) -> dict[str, str]:
    """
    Build and cache a simple map:
      species_name -> class ("PAH", "AH", "noring")

    This is the interface used by solver code that only needs the class
    labels and does not need RDKit mol objects.
    """
    df = classify_species(species_file)
    return df.set_index("species")["class"].to_dict()

def build_class_map_from_csv(csv_path: str | Path) -> dict[str, str]:
    """
    Build species -> class map from an existing species_ring_classification.csv.
    CSV must have columns: species, class.
    """
    csv_path = Path(csv_path)
    import pandas as pd
    df = pd.read_csv(csv_path, usecols=["species", "class"])
    return df.set_index("species")["class"].to_dict()