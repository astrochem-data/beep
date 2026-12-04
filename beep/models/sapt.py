"""SAPT workflow configuration."""
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .base import ServerConfig, lowercase_str, QC_KEYWORDS_DESCRIPTION


EntrySelection = Union[Literal["all"], List[str], Dict[str, List[str]]]


class SaptConfig(BaseModel):
    """Configuration for symmetry-adapted perturbation theory calculations."""

    workflow: Literal["sapt"] = Field(..., description="Must be 'sapt'")
    server: ServerConfig = Field(
        default_factory=ServerConfig,
        description="QCFractal server connection settings",
    )
    molecule: str = Field(..., min_length=1, description="Name of the target adsorbate")
    surface_model: str = Field(
        ...,
        min_length=1,
        description=(
            "OptimizationDataset whose entry names are the surface clusters; the "
            "binding sites of cluster <c> are in the OptimizationDataset "
            "'<molecule>_<c>' (the layout the sampling workflow writes)"
        ),
    )
    small_molecule_collection: str = Field(
        "Small_molecules",
        description=(
            "OptimizationDataset holding the isolated adsorbate '<molecule>', "
            "optimized at optimization_spec. Its atom count splits each binding "
            "site into surface (first atoms) and adsorbate (last atoms), and its "
            "charge and multiplicity are the adsorbate fragment's defaults"
        ),
    )
    adsorbate_atoms: Optional[int] = Field(
        None,
        gt=0,
        description=(
            "Number of adsorbate atoms at the end of every binding site. Overrides "
            "the lookup in small_molecule_collection, which is then not read"
        ),
    )
    optimization_spec: str = Field(
        ...,
        min_length=1,
        description="Specification used for the optimized binding-site structures",
    )
    entries: EntrySelection = Field(
        "all",
        description=(
            "Binding-site entries to process: 'all', a global entry list, "
            "or a mapping from cluster name to entry list"
        ),
    )
    exclude_clusters: List[str] = Field(
        default_factory=list,
        description="Surface cluster names to exclude",
    )

    method: str = Field("sapt0", min_length=1, description="SAPT energy method")
    basis: str = Field("jun-cc-pvdz", min_length=1, description="Orbital basis set")
    program: str = Field("psi4", min_length=1, description="QC program")
    qc_keywords: Dict[str, object] = Field(
        default_factory=lambda: {
            "scf_type": "df",
            "freeze_core": True,
            "guess": "sad",
        },
        description=QC_KEYWORDS_DESCRIPTION + " Without 'reference', UHF is used "
        "when a fragment is open-shell.",
    )
    sapt_tag: Optional[str] = Field(
        "sapt",
        description="QCFractal compute tag for SAPT tasks",
    )
    dry_run: bool = Field(
        False,
        description=(
            "If true, build fragmented SAPT entries and write the plan report "
            "without creating/submitting QCFractal records"
        ),
    )
    wait_for_completion: bool = Field(
        False,
        description="If true, poll submitted SAPT records until they finish",
    )
    wait_interval: int = Field(
        600,
        ge=1,
        description="Polling interval in seconds when wait_for_completion is true",
    )

    surface_charge: int = Field(0, description="Charge of the surface fragment")
    surface_multiplicity: int = Field(
        1,
        ge=1,
        description="Spin multiplicity of the surface fragment",
    )
    molecule_charge: Optional[int] = Field(
        None,
        description=(
            "Charge of the adsorbate fragment. Default: the charge of the adsorbate "
            "in small_molecule_collection (0 when adsorbate_atoms is given)"
        ),
    )
    molecule_multiplicity: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Spin multiplicity of the adsorbate fragment. Default: the multiplicity "
            "of the adsorbate in small_molecule_collection (1 when adsorbate_atoms "
            "is given)"
        ),
    )

    _lower_optimization_spec = field_validator("optimization_spec")(lowercase_str)
    _lower_method = field_validator("method")(lowercase_str)
    _lower_basis = field_validator("basis")(lowercase_str)
    _lower_program = field_validator("program")(lowercase_str)
