"""Tests for pure SAPT molecule-fragment utilities."""
from types import SimpleNamespace

import numpy as np
import pytest
from qcelemental.models import Molecule

from beep.core.sapt import (
    HARTREE_TO_KCAL_MOL,
    build_sapt_molecule,
    extract_sapt_components,
)


def _combined_structure(cluster, adsorbate_symbols):
    adsorbate_geometry = np.arange(
        len(adsorbate_symbols) * 3,
        dtype=float,
    ).reshape(-1, 3) + 100.0
    return Molecule(
        symbols=list(cluster.symbols) + list(adsorbate_symbols),
        geometry=np.vstack([cluster.geometry, adsorbate_geometry]),
        fix_com=True,
        fix_orientation=True,
    )


def test_build_sapt_molecule_for_w5_so2(ws5_cluster):
    structure = _combined_structure(ws5_cluster, ["S", "O", "O"])
    fragmented = build_sapt_molecule(structure, 3)

    assert [len(fragment) for fragment in fragmented.fragments] == [15, 3]
    assert list(fragmented.symbols[fragmented.fragments[1]]) == ["S", "O", "O"]
    assert fragmented.fragment_charges == [0.0, 0.0]
    assert fragmented.fragment_multiplicities == [1, 1]
    assert np.allclose(fragmented.geometry, structure.geometry)


def test_build_sapt_molecule_for_w22_diol(w22_cluster):
    diol_symbols = ["C", "C", "O", "O", "H", "H", "H", "H", "H", "H"]
    structure = _combined_structure(w22_cluster, diol_symbols)
    fragmented = build_sapt_molecule(structure, len(diol_symbols))

    assert [len(fragment) for fragment in fragmented.fragments] == [66, 10]
    assert list(fragmented.symbols[fragmented.fragments[1]]) == diol_symbols


def test_build_sapt_molecule_preserves_fragment_metadata(ws5_cluster):
    structure = _combined_structure(ws5_cluster, ["O", "H"])
    fragmented = build_sapt_molecule(
        structure,
        2,
        molecule_charge=0,
        molecule_multiplicity=2,
    )

    assert fragmented.fragment_charges == [0.0, 0.0]
    assert fragmented.fragment_multiplicities == [1, 2]
    assert fragmented.molecular_multiplicity == 2


def test_build_sapt_molecule_works_for_any_surface_composition():
    """No water-only assumption: a CO2 cluster with a CO2 adsorbate splits on
    the adsorbate atom count alone."""
    symbols = ["C", "O", "O"] * 4
    structure = Molecule(
        symbols=symbols,
        geometry=np.arange(len(symbols) * 3, dtype=float).reshape(-1, 3),
        fix_com=True,
        fix_orientation=True,
    )
    fragmented = build_sapt_molecule(structure, 3)

    assert [len(fragment) for fragment in fragmented.fragments] == [9, 3]


def test_build_sapt_molecule_couples_open_shell_fragments_high_spin():
    """Two OH radicals (doublets) couple to a triplet dimer."""
    structure = Molecule(
        symbols=["O", "H", "O", "H"],
        geometry=np.array([[0.0, 0, 0], [1.8, 0, 0], [5.0, 0, 0], [6.8, 0, 0]]),
        molecular_multiplicity=3,
        fix_com=True,
        fix_orientation=True,
    )
    fragmented = build_sapt_molecule(
        structure, 2, surface_multiplicity=2, molecule_multiplicity=2,
    )

    assert fragmented.fragment_multiplicities == [2, 2]
    assert fragmented.molecular_multiplicity == 3


def test_build_sapt_molecule_rejects_structure_without_surface(ws5_cluster):
    with pytest.raises(ValueError, match="at least one surface atom"):
        build_sapt_molecule(ws5_cluster, len(ws5_cluster.symbols))


def _sapt_qcvars(case=str.lower):
    values = {
        "SAPT0 ELST ENERGY": -0.010,
        "SAPT0 EXCH ENERGY": 0.006,
        "SAPT0 IND ENERGY": -0.003,
        "SAPT0 DISP ENERGY": -0.004,
        "SAPT0 TOTAL ENERGY": -0.011,
    }
    return {case(key): value for key, value in values.items()}


def test_extract_sapt_components_from_qcfractal_record():
    """A QCFractal record keeps the QC variables, lowercased, in
    ``properties``; its ``extras`` is an empty dict."""
    record = SimpleNamespace(properties=_sapt_qcvars(), extras={})
    result = extract_sapt_components(record)

    assert result["electrostatics_kcal_mol"] == pytest.approx(
        -0.010 * HARTREE_TO_KCAL_MOL
    )
    assert result["exchange_kcal_mol"] == pytest.approx(
        0.006 * HARTREE_TO_KCAL_MOL
    )
    assert result["induction_kcal_mol"] == pytest.approx(
        -0.003 * HARTREE_TO_KCAL_MOL
    )
    assert result["dispersion_kcal_mol"] == pytest.approx(
        -0.004 * HARTREE_TO_KCAL_MOL
    )
    assert result["total_sapt_kcal_mol"] == pytest.approx(
        -0.011 * HARTREE_TO_KCAL_MOL
    )


def test_extract_sapt_components_from_qcengine_result_extras():
    """A plain QCEngine result keeps them under extras['qcvars']."""
    result = SimpleNamespace(properties=None, extras={"qcvars": _sapt_qcvars(str.upper)})

    assert extract_sapt_components(result)["total_sapt_kcal_mol"] == pytest.approx(
        -0.011 * HARTREE_TO_KCAL_MOL
    )


def test_extract_sapt_components_accepts_uppercase_serialized_record():
    source = {"extras": {"qcvars": _sapt_qcvars(str.upper)}}
    result = extract_sapt_components(source, method="SAPT0")

    assert result["total_sapt_kcal_mol"] == pytest.approx(
        -0.011 * HARTREE_TO_KCAL_MOL
    )


def test_extract_sapt_components_accepts_generic_sapt_qcvars():
    qcvars = {
        key.replace("sapt0", "sapt"): value
        for key, value in _sapt_qcvars().items()
    }
    result = extract_sapt_components(qcvars)

    assert result["total_sapt_kcal_mol"] == pytest.approx(
        -0.011 * HARTREE_TO_KCAL_MOL
    )


def test_extract_sapt_components_rejects_missing_component():
    qcvars = _sapt_qcvars()
    del qcvars["sapt0 disp energy"]

    with pytest.raises(KeyError, match="sapt0 disp energy"):
        extract_sapt_components(qcvars)
