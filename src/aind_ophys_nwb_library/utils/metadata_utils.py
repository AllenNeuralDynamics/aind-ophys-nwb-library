"""NWB packaging metadata reads over the shared ``CoreMetadata``."""

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aind_data_schema.components.identifiers import Code, DataAsset
from aind_pophys_metadata import (
    RAW_FORMAT_TIFF_STACK,
    CoreMetadata,
    SchemaVersion,
    find_one,
    io,
)
from aind_pophys_metadata import processing as shared_processing


logger = logging.getLogger(__name__)

#: ``process_name`` logging context.
PROCESS_NAME = "aind-ophys-nwb"

PROCEDURES_FILE = "procedures.json"

#: Key added to each shared plane record, pairing it with its canonical id.
PLANE_ID_KEY = "plane_id"

#: Key added to each shared plane record: the index of the plane's coupled
#: pair (its temporal group), or ``None`` when the metadata records no pairing.
PLANE_GROUP_KEY = "plane_group"

#: ``DataProcess.name``. Set explicitly because the converter also uses
#: ``ProcessName.FILE_FORMAT_CONVERSION``, so both would otherwise derive the
#: same default name ("File format conversion") and the run-level aggregator
#: rejects a merged document with duplicate process names. Both steps run
#: once per session, so a plane id cannot separate them.
DATA_PROCESS_NAME = "NWB packaging"


class SessionType(Enum):
    """How the acquisition is packaged into NWB.

    Decided by plane count.
    """

    MULTIPLANE = "multiplane"
    SINGLE_PLANE_WITH_EPOCHS = "single_plane_with_epochs"
    SINGLE_PLANE = "single_plane"


def plane_location(plane: Dict[str, Any]) -> str:
    """Render one plane's NWB ``ImagingPlane.location`` description string.

    Parameters
    ----------
    plane : dict
        One shared plane record.

    Returns
    -------
    str
        The location string; missing fields read as ``unknown``.
    """
    structure = plane.get("structure") or "unknown"
    depth = plane.get("depth")
    return f"Structure: {structure} Depth: {'unknown' if depth is None else depth}"


@dataclass(frozen=True)
class NwbInstrument:
    """The microscope, as ``aind_pophys_metadata`` reports it.

    A minimal ``metadata.json`` states these; v1 and v2 values are derived
    from the AIND instrument id.
    """

    name: Optional[str] = None
    manufacturer: Optional[str] = None
    description: Optional[str] = None


@dataclass(frozen=True)
class NwbSession:
    """Session and subject fields for an NWB file built without core files."""

    start_time: Optional[str] = None
    dataset_name: Optional[str] = None
    institution: Optional[str] = None
    subject_id: Optional[str] = None
    sex: Optional[str] = None
    species: Optional[str] = None
    date_of_birth: Optional[str] = None
    genotype: Optional[str] = None
    #: Optional NWB fields the input does not supply, in declaration order.
    missing_optional: Tuple[str, ...] = ()


@dataclass(frozen=True)
class NwbMetadata:
    """Minimal metadata the NWB packaging step consumes.

    Each entry of ``planes`` is a shared plane record with added ``plane_id``
    and ``plane_group`` keys, ordered by ``plane_index``.
    """

    schema_version: str
    core_file: Path
    planes: Tuple[Dict[str, Any], ...]
    frame_rate: float
    instrument_id: Optional[str] = None
    excitation_wavelength: Optional[float] = None
    emission_wavelength: Optional[float] = None
    indicator: Optional[str] = None
    genotype: Optional[str] = None
    subject_id: Optional[str] = None
    dataset_name: Optional[str] = None
    session: NwbSession = NwbSession()
    instrument: NwbInstrument = NwbInstrument()
    #: ``(tiff_stem, label)`` per stimulus epoch, naming the NWB epochs.
    epoch_labels: Tuple[Tuple[str, str], ...] = ()
    #: Raw movie layout (``aind_pophys_metadata.RAW_FORMATS``), or ``None``.
    raw_format: Optional[str] = None

    @property
    def minimal(self) -> bool:
        """Return whether the input is a minimal ``metadata.json``."""
        return self.schema_version == str(SchemaVersion.MINIMAL)

    @property
    def plane_ids(self) -> Tuple[str, ...]:
        """Return the canonical plane ids in acquisition order."""
        return tuple(plane[PLANE_ID_KEY] for plane in self.planes)

    @property
    def single_plane(self) -> bool:
        """Return whether the acquisition has exactly one imaging plane."""
        return len(self.planes) == 1


def _material_name(node: dict) -> Optional[str]:
    """Return the first named entry of ``node["injection_materials"]``.

    Parameters
    ----------
    node : dict
        A raw procedures sub-document.

    Returns
    -------
    str or None
        The material name, or ``None`` when the key is absent or unnamed.
    """
    for material in node.get("injection_materials") or []:
        if isinstance(material, dict) and material.get("name"):
            return str(material["name"])
    return None


def _walk_for_material(node: Any) -> Optional[str]:
    """Return the first injection-material name at or below ``node``.

    Parameters
    ----------
    node : Any
        Any node of the raw procedures document.

    Returns
    -------
    str or None
        The material name, or ``None`` when none is present in this subtree.
    """
    if isinstance(node, dict):
        found = _material_name(node)
        if found is not None:
            return found
        children: Any = node.values()
    elif isinstance(node, list):
        children = node
    else:
        return None
    for child in children:
        found = _walk_for_material(child)
        if found is not None:
            return found
    return None


def get_injection_material(procedures_raw: Optional[dict]) -> Optional[str]:
    """First injected material name found anywhere in ``procedures.json``.

    Searched recursively, so the v1 and v2 procedure layouts both resolve.

    Parameters
    ----------
    procedures_raw : dict, optional
        Raw ``procedures.json`` dict, or ``None`` when absent.

    Returns
    -------
    str or None
        The material name (e.g. the GCaMP variant), or ``None``.
    """
    if not procedures_raw:
        return None
    return _walk_for_material(procedures_raw)


def session_type(plane_count: int, has_epochs: bool) -> SessionType:
    """Classify the acquisition from plane count and epoch presence.

    Parameters
    ----------
    plane_count : int
        Number of imaging planes resolved from the acquisition metadata.
    has_epochs : bool
        Whether an ``epoch_locations.json`` was found in the processed mount.

    Returns
    -------
    SessionType
        ``MULTIPLANE`` when more than one plane, otherwise
        ``SINGLE_PLANE_WITH_EPOCHS`` or ``SINGLE_PLANE``.
    """
    if plane_count > 1:
        return SessionType.MULTIPLANE
    return SessionType.SINGLE_PLANE_WITH_EPOCHS if has_epochs else SessionType.SINGLE_PLANE


def uses_sync_timestamps(session: SessionType, raw_format: Optional[str]) -> bool:
    """Return whether each plane's traces are timestamped from a sync file.

    A multiplane mesoscope session interleaves planes in time, so each plane
    takes its own share of the sync vsync edges. The planes of a multiplane
    TIFF stack are strips of the same frame, so they share the frame clock
    and are timed from the frame rate, like a single plane.

    Parameters
    ----------
    session : SessionType
        The session type.
    raw_format : str or None
        The raw movie layout.

    Returns
    -------
    bool
        ``True`` for a multiplane session that is not a TIFF stack.
    """
    return session is SessionType.MULTIPLANE and raw_format != RAW_FORMAT_TIFF_STACK


def plane_groups(records: List[Dict[str, Any]], version: SchemaVersion) -> List[Optional[int]]:
    """Return each plane's coupled-pair index, whichever way the metadata records it.

    v1 and minimal documents record the pair index itself as
    ``coupled_plane_index``. v2 records the partner plane's ``plane_index``, so
    pairs are numbered in plane-index order.

    Parameters
    ----------
    records : list of dict
        Shared plane records, ordered by ``plane_index``.
    version : aind_pophys_metadata.SchemaVersion
        Schema version of the document the records came from.

    Returns
    -------
    list of int or None
        One pair index per record; ``None`` where no coupling is recorded.

    Raises
    ------
    ValueError
        If a v2 plane's partner is missing or does not name the plane back.
    """
    coupled = [record["coupled_plane_index"] for record in records]
    if version is not SchemaVersion.V2:
        return coupled
    position_of = {record["plane_index"]: i for i, record in enumerate(records)}
    groups: List[Optional[int]] = [None] * len(records)
    next_group = 0
    for i, record in enumerate(records):
        if coupled[i] is None or groups[i] is not None:
            continue
        j = position_of.get(coupled[i])
        if j is None or j == i or coupled[j] != record["plane_index"]:
            raise ValueError(
                f"Plane index {record['plane_index']} declares coupled plane "
                f"{coupled[i]}, which is missing or not coupled back to it."
            )
        groups[i] = groups[j] = next_group
        next_group += 1
    return groups


def identified_planes(core: CoreMetadata) -> Tuple[Dict[str, Any], ...]:
    """Order the shared plane records and pair each with its canonical id.

    Parameters
    ----------
    core : aind_pophys_metadata.CoreMetadata
        The located core metadata document.

    Returns
    -------
    tuple of dict
        One record per plane, ordered by ``plane_index`` and each carrying an
        added ``plane_id`` and ``plane_group``.
    """
    records = sorted(core.get_plane_records(), key=lambda record: record["plane_index"])
    groups = plane_groups(records, core.version)
    return tuple(
        {**record, PLANE_ID_KEY: plane_id, PLANE_GROUP_KEY: group}
        for record, plane_id, group in zip(records, core.get_fov_ids(), groups, strict=True)
    )


def load_nwb_metadata(raw_dir: Path) -> NwbMetadata:
    """Read metadata for NWB packaging from the raw mount.

    The frame rate falls back to ``platform.json`` when the core file omits it.

    Parameters
    ----------
    raw_dir : Path
        Directory searched recursively for the core metadata files.

    Returns
    -------
    NwbMetadata
        The minimal fields this step consumes.

    Raises
    ------
    FileNotFoundError
        If no core metadata file is found.
    ValueError
        If the input is ambiguous, if no imaging plane can be resolved, or if
        no frame rate can be resolved from any source.
    """
    raw_dir = Path(raw_dir)
    core = CoreMetadata.load(raw_dir)
    procedures_path = find_one(raw_dir, PROCEDURES_FILE, required=False)
    procedures_raw = io.load_json(procedures_path) if procedures_path else None

    planes = identified_planes(core)
    if not planes:
        raise ValueError(
            f"No imaging planes found in {core.core_path.name} (schema "
            f"{core.version}); NWB packaging has nothing to write."
        )

    # Every NWB imaging plane needs an imaging_rate, so an asset without one
    # cannot be packaged at all and fails here, naming the file and schema
    # version.
    frame_rate = core.get_frame_rate(required=True)
    session = _session_fields(core)

    subject = core.subject_raw or {}
    # v1 keeps the genotype at the top level, v2 under subject_details.
    genotype = (
        subject.get("genotype")
        or (subject.get("subject_details") or {}).get("genotype")
        or session.genotype
    )
    indicator = get_injection_material(procedures_raw) or genotype
    return NwbMetadata(
        schema_version=str(core.version),
        core_file=core.core_path,
        planes=planes,
        frame_rate=frame_rate,
        instrument_id=core.get_instrument_id(),
        excitation_wavelength=core.get_excitation_wavelength(),
        emission_wavelength=core.get_emission_wavelength(),
        indicator=indicator,
        genotype=genotype,
        subject_id=core.get_subject_id(),
        dataset_name=core.get_dataset_name(),
        session=session,
        instrument=NwbInstrument(**core.get_instrument()),
        epoch_labels=tuple(
            (epoch["tiff_stem"], epoch["label"])
            for epoch in core.get_epoch_records()
            if epoch["tiff_stem"] and epoch["label"]
        ),
        raw_format=core.get_raw_format(),
    )


def _session_fields(core: CoreMetadata) -> NwbSession:
    """Read the session and subject fields, failing on a minimal document's missing start time.

    Parameters
    ----------
    core : aind_pophys_metadata.CoreMetadata
        The located core metadata document.

    Returns
    -------
    NwbSession
        The session and subject fields.

    Raises
    ------
    ValueError
        If the input is a minimal document with no session start time.
    """
    report = core.check_nwb_requirements()
    if core.version is SchemaVersion.MINIMAL and "session_start_time" in report.missing_required:
        raise ValueError(
            f"No session start time in {core.core_path.name}: set session_start_time, "
            "or give the first epoch a start_time. An NWB file cannot be written without one."
        )
    details = core.get_subject_details()
    return NwbSession(
        start_time=core.get_session_start_time(),
        dataset_name=core.get_dataset_name(),
        institution=core.get_institution(),
        subject_id=core.get_subject_id(),
        sex=details["sex"],
        species=details["species"],
        date_of_birth=details["date_of_birth"],
        genotype=details["genotype"],
        missing_optional=report.missing_optional,
    )


def build_nwb_code(parameters: dict) -> Code:
    """Construct the v2 ``Code`` block for NWB packaging.

    ``input_data`` is attached later with :func:`attach_input_data`.

    Parameters
    ----------
    parameters : dict
        Resolved run parameters recorded on the code block.

    Returns
    -------
    Code
        The populated code block.
    """
    return shared_processing.build_code(__name__, parameters=parameters)


def attach_input_data(code: Code, input_data: List[str]) -> None:
    """Record resolved input artifacts on an already-built ``Code``.

    Parameters
    ----------
    code : Code
        The code block to populate.
    input_data : list of str
        Input artifact path(s)/asset name(s), relative to their mount root.
    """
    code.input_data = [DataAsset(name=name) for name in input_data]
