"""
DICOM file loader with PACS integration utilities.

Provides DICOM parsing, pixel data extraction, metadata handling,
and basic PACS C-FIND/C-MOVE query support for clinical deployment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DICOMMetadata:
    """Structured representation of essential DICOM metadata tags."""

    patient_id: str = ""
    patient_name: str = ""
    study_date: str = ""
    study_description: str = ""
    series_description: str = ""
    modality: str = ""
    institution_name: str = ""
    manufacturer: str = ""
    rows: int = 0
    columns: int = 0
    pixel_spacing: tuple[float, float] = (1.0, 1.0)
    bits_allocated: int = 16
    photometric_interpretation: str = ""
    window_center: Optional[float] = None
    window_width: Optional[float] = None
    sop_instance_uid: str = ""
    study_instance_uid: str = ""
    series_instance_uid: str = ""
    extra_tags: dict[str, Any] = field(default_factory=dict)


class DICOMLoader:
    """
    DICOM file loader and pixel data extractor.

    Handles DICOM parsing, transfer syntax decoding, windowing,
    and conversion to numpy arrays suitable for deep learning pipelines.

    Args:
        apply_windowing: Whether to apply DICOM window center/width.
        normalize_pixels: Whether to normalize pixel values to [0, 255].
        default_window_center: Fallback window center if not in DICOM tags.
        default_window_width: Fallback window width if not in DICOM tags.
    """

    def __init__(
        self,
        apply_windowing: bool = True,
        normalize_pixels: bool = True,
        default_window_center: float = 40.0,
        default_window_width: float = 400.0,
    ) -> None:
        self.apply_windowing = apply_windowing
        self.normalize_pixels = normalize_pixels
        self.default_window_center = default_window_center
        self.default_window_width = default_window_width

        try:
            import pydicom  # noqa: F401

            self._pydicom_available = True
        except ImportError:
            self._pydicom_available = False
            logger.warning(
                "pydicom not installed. DICOM loading will be unavailable. "
                "Install with: pip install pydicom"
            )

    def _ensure_pydicom(self) -> None:
        if not self._pydicom_available:
            raise ImportError(
                "pydicom is required for DICOM loading. "
                "Install with: pip install pydicom"
            )

    def load(self, path: str | Path) -> tuple[np.ndarray, DICOMMetadata]:
        """
        Load a DICOM file and extract pixel data and metadata.

        Args:
            path: Path to the DICOM file.

        Returns:
            Tuple of (pixel_array, metadata).
        """
        self._ensure_pydicom()
        import pydicom

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DICOM file not found: {path}")

        ds = pydicom.dcmread(str(path))
        metadata = self._extract_metadata(ds)
        pixel_array = self._extract_pixels(ds)

        logger.info(
            "Loaded DICOM: %s (%dx%d, %s)",
            path.name,
            metadata.columns,
            metadata.rows,
            metadata.modality,
        )
        return pixel_array, metadata

    def _extract_metadata(self, ds: Any) -> DICOMMetadata:
        """Extract metadata from a pydicom Dataset."""

        def safe_get(tag: str, default: Any = "") -> Any:
            return getattr(ds, tag, default) if hasattr(ds, tag) else default

        pixel_spacing_raw = safe_get("PixelSpacing", [1.0, 1.0])
        pixel_spacing = (float(pixel_spacing_raw[0]), float(pixel_spacing_raw[1]))

        wc = safe_get("WindowCenter", None)
        ww = safe_get("WindowWidth", None)

        # Handle multi-valued window center/width
        if isinstance(wc, (list, type(None))) is False:
            try:
                wc = float(wc)
            except (TypeError, ValueError):
                wc = None
        elif isinstance(wc, list) and len(wc) > 0:
            wc = float(wc[0])

        if isinstance(ww, (list, type(None))) is False:
            try:
                ww = float(ww)
            except (TypeError, ValueError):
                ww = None
        elif isinstance(ww, list) and len(ww) > 0:
            ww = float(ww[0])

        return DICOMMetadata(
            patient_id=str(safe_get("PatientID")),
            patient_name=str(safe_get("PatientName")),
            study_date=str(safe_get("StudyDate")),
            study_description=str(safe_get("StudyDescription")),
            series_description=str(safe_get("SeriesDescription")),
            modality=str(safe_get("Modality")),
            institution_name=str(safe_get("InstitutionName")),
            manufacturer=str(safe_get("Manufacturer")),
            rows=int(safe_get("Rows", 0)),
            columns=int(safe_get("Columns", 0)),
            pixel_spacing=pixel_spacing,
            bits_allocated=int(safe_get("BitsAllocated", 16)),
            photometric_interpretation=str(
                safe_get("PhotometricInterpretation")
            ),
            window_center=wc,
            window_width=ww,
            sop_instance_uid=str(safe_get("SOPInstanceUID")),
            study_instance_uid=str(safe_get("StudyInstanceUID")),
            series_instance_uid=str(safe_get("SeriesInstanceUID")),
        )

    def _extract_pixels(self, ds: Any) -> np.ndarray:
        """Extract and process pixel data from a pydicom Dataset."""
        import pydicom

        pixel_array = ds.pixel_array.astype(np.float32)

        # Apply rescale slope/intercept if present
        slope = getattr(ds, "RescaleSlope", 1.0)
        intercept = getattr(ds, "RescaleIntercept", 0.0)
        pixel_array = pixel_array * float(slope) + float(intercept)

        # Invert if MONOCHROME1 (white = low density)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

        # Apply windowing
        if self.apply_windowing:
            wc = getattr(ds, "WindowCenter", self.default_window_center)
            ww = getattr(ds, "WindowWidth", self.default_window_width)
            if isinstance(wc, (list,)):
                wc = float(wc[0])
            if isinstance(ww, (list,)):
                ww = float(ww[0])
            wc, ww = float(wc), float(ww)

            lower = wc - ww / 2
            upper = wc + ww / 2
            pixel_array = np.clip(pixel_array, lower, upper)

        # Normalize to [0, 255]
        if self.normalize_pixels:
            pmin, pmax = pixel_array.min(), pixel_array.max()
            if pmax - pmin > 1e-8:
                pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
            pixel_array = pixel_array.astype(np.uint8)

        return pixel_array

    def load_series(
        self, directory: str | Path
    ) -> list[tuple[np.ndarray, DICOMMetadata]]:
        """
        Load all DICOM files in a directory (single series).

        Args:
            directory: Path to directory containing DICOM files.

        Returns:
            List of (pixel_array, metadata) tuples sorted by instance number.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        results = []
        for dcm_path in sorted(directory.glob("*.dcm")):
            try:
                results.append(self.load(dcm_path))
            except Exception as exc:
                logger.warning("Skipping %s: %s", dcm_path.name, exc)

        logger.info("Loaded %d DICOM files from %s", len(results), directory)
        return results


@dataclass
class PACSQueryParams:
    """Parameters for a PACS C-FIND query."""

    patient_id: str = ""
    patient_name: str = ""
    study_date: str = ""
    modality: str = ""
    study_description: str = ""
    accession_number: str = ""
    query_retrieve_level: str = "STUDY"


class PACSClient:
    """
    Basic PACS client for C-FIND and C-MOVE operations.

    Requires pynetdicom for network communication with PACS servers.

    Args:
        ae_title: Application Entity title for this client.
        pacs_host: PACS server hostname or IP.
        pacs_port: PACS server port.
        pacs_ae_title: PACS server AE title.
    """

    def __init__(
        self,
        ae_title: str = "MEDXPERT_SCU",
        pacs_host: str = "localhost",
        pacs_port: int = 11112,
        pacs_ae_title: str = "PACS_SCP",
    ) -> None:
        self.ae_title = ae_title
        self.pacs_host = pacs_host
        self.pacs_port = pacs_port
        self.pacs_ae_title = pacs_ae_title

        try:
            import pynetdicom  # noqa: F401

            self._pynetdicom_available = True
        except ImportError:
            self._pynetdicom_available = False
            logger.warning(
                "pynetdicom not installed. PACS queries unavailable. "
                "Install with: pip install pynetdicom"
            )

    def _ensure_pynetdicom(self) -> None:
        if not self._pynetdicom_available:
            raise ImportError(
                "pynetdicom is required for PACS operations. "
                "Install with: pip install pynetdicom"
            )

    def query_studies(
        self, params: PACSQueryParams
    ) -> list[dict[str, str]]:
        """
        Execute a C-FIND query against the PACS server.

        Args:
            params: Query parameters for filtering studies.

        Returns:
            List of matching study records as dictionaries.
        """
        self._ensure_pynetdicom()
        from pydicom.dataset import Dataset
        from pynetdicom import AE
        from pynetdicom.sop_class import (
            StudyRootQueryRetrieveInformationModelFind,
        )

        ae = AE(ae_title=self.ae_title)
        ae.add_requested_context(StudyRootQueryRetrieveInformationModelFind)

        ds = Dataset()
        ds.QueryRetrieveLevel = params.query_retrieve_level
        ds.PatientID = params.patient_id
        ds.PatientName = params.patient_name
        ds.StudyDate = params.study_date
        ds.Modality = params.modality
        ds.StudyDescription = params.study_description
        ds.AccessionNumber = params.accession_number
        ds.StudyInstanceUID = ""

        results: list[dict[str, str]] = []
        assoc = ae.associate(self.pacs_host, self.pacs_port, ae_title=self.pacs_ae_title)

        if assoc.is_established:
            responses = assoc.send_c_find(
                ds, StudyRootQueryRetrieveInformationModelFind
            )
            for status, identifier in responses:
                if status and identifier:
                    record = {
                        "patient_id": str(getattr(identifier, "PatientID", "")),
                        "study_date": str(getattr(identifier, "StudyDate", "")),
                        "modality": str(getattr(identifier, "Modality", "")),
                        "description": str(
                            getattr(identifier, "StudyDescription", "")
                        ),
                        "study_uid": str(
                            getattr(identifier, "StudyInstanceUID", "")
                        ),
                    }
                    results.append(record)
            assoc.release()
        else:
            logger.error("Failed to establish PACS association.")

        logger.info("C-FIND returned %d results.", len(results))
        return results

    def retrieve_study(
        self,
        study_instance_uid: str,
        output_dir: str | Path,
    ) -> Path:
        """
        Execute a C-MOVE to retrieve a study from PACS.

        Args:
            study_instance_uid: UID of the study to retrieve.
            output_dir: Directory to store retrieved DICOM files.

        Returns:
            Path to the output directory.
        """
        self._ensure_pynetdicom()
        from pydicom.dataset import Dataset
        from pynetdicom import AE
        from pynetdicom.sop_class import (
            StudyRootQueryRetrieveInformationModelMove,
        )

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        ae = AE(ae_title=self.ae_title)
        ae.add_requested_context(StudyRootQueryRetrieveInformationModelMove)

        ds = Dataset()
        ds.QueryRetrieveLevel = "STUDY"
        ds.StudyInstanceUID = study_instance_uid

        assoc = ae.associate(self.pacs_host, self.pacs_port, ae_title=self.pacs_ae_title)
        if assoc.is_established:
            responses = assoc.send_c_move(
                ds, self.ae_title, StudyRootQueryRetrieveInformationModelMove
            )
            for status, _ in responses:
                if status:
                    logger.debug("C-MOVE status: 0x%04x", status.Status)
            assoc.release()
            logger.info("Retrieved study %s to %s", study_instance_uid, output_path)
        else:
            logger.error("Failed to establish PACS association for C-MOVE.")

        return output_path
