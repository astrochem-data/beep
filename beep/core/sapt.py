"""Pure molecule-fragment utilities for SAPT workflows."""
from collections.abc import Mapping
from typing import Any

import qcelemental as qcel
from qcelemental.models import Molecule


HARTREE_TO_KCAL_MOL = qcel.constants.conversion_factor("hartree", "kcal/mol")
SAPT_COMPONENT_LABELS = {
    "electrostatics": "elst",
    "exchange": "exch",
    "induction": "ind",
    "dispersion": "disp",
    "total_sapt": "total",
}


def build_sapt_molecule(
    structure: Molecule,
    adsorbate_atoms: int,
    *,
    surface_charge: int = 0,
    surface_multiplicity: int = 1,
    molecule_charge: int = 0,
    molecule_multiplicity: int = 1,
) -> Molecule:
    """Create a two-fragment SAPT molecule from an optimized binding site.

    BEEP binding sites list the surface atoms first and the adsorbate atoms
    last (the last ``adsorbate_atoms``), whatever the surface is made of. The
    total multiplicity couples the unpaired electrons of both fragments
    high-spin, as the sampled complexes do.
    """
    atom_count = len(structure.symbols)
    surface_atom_count = atom_count - adsorbate_atoms
    if adsorbate_atoms < 1 or surface_atom_count < 1:
        raise ValueError(
            f"Structure has {atom_count} atoms; a SAPT dimer needs at least one "
            f"surface atom besides the {adsorbate_atoms} adsorbate atoms."
        )

    surface_fragment = list(range(surface_atom_count))
    molecule_fragment = list(range(surface_atom_count, atom_count))
    return Molecule(
        symbols=list(structure.symbols),
        geometry=structure.geometry,
        molecular_charge=surface_charge + molecule_charge,
        molecular_multiplicity=surface_multiplicity + molecule_multiplicity - 1,
        fragments=[surface_fragment, molecule_fragment],
        fragment_charges=[surface_charge, molecule_charge],
        fragment_multiplicities=[
            surface_multiplicity,
            molecule_multiplicity,
        ],
        fix_com=True,
        fix_orientation=True,
    )


def _qcvars_from_source(source: Any) -> dict[str, Any]:
    """Return a case-normalized QC-variable mapping.

    A QCFractal singlepoint record keeps the program's QC variables,
    lowercased, in ``record.properties`` (the server moves them out of the
    result's ``extras``); a plain QCEngine result or a serialized one keeps
    them under ``extras["qcvars"]``.
    """
    if isinstance(source, Mapping):
        data = source
    else:
        properties = getattr(source, "properties", None)
        extras = getattr(source, "extras", None)
        if isinstance(properties, Mapping) and properties:
            data = properties
        elif isinstance(extras, Mapping) and extras:
            data = extras
        elif hasattr(source, "dict"):
            data = source.dict()
        else:
            raise TypeError("SAPT result source must be a mapping or record object")

    if isinstance(data.get("extras"), Mapping):
        data = data["extras"]
    if isinstance(data.get("qcvars"), Mapping):
        data = data["qcvars"]
    return {str(key).lower(): value for key, value in data.items()}


def extract_sapt_components(source: Any, method: str = "sapt0") -> dict[str, float]:
    """Extract SAPT components from QC variables and convert to kcal/mol.

    ``source`` may be a QCFractal singlepoint record, its serialized mapping,
    an ``extras`` mapping, or the QC-variable mapping itself.
    """
    qcvars = _qcvars_from_source(source)
    method_name = method.strip().lower()
    result: dict[str, float] = {}
    missing: list[str] = []

    for component, label in SAPT_COMPONENT_LABELS.items():
        candidates = [
            f"{method_name} {label} energy",
            f"sapt {label} energy",
        ]
        value = next((qcvars[key] for key in candidates if key in qcvars), None)
        if value is None:
            missing.append(candidates[0])
            continue
        result[f"{component}_kcal_mol"] = float(value) * HARTREE_TO_KCAL_MOL

    if missing:
        raise KeyError("Missing SAPT QC variables: " + ", ".join(missing))
    return result
