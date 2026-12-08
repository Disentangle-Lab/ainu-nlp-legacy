"""Base connector protocol and license verification gate.

Every external source MUST be registered in `config/sources_catalog.json` with
separate `text_license` and `annotation_license` fields. Public CLDF/Parquet
builders consult `LicenseGate.is_redistributable(source_id)` before exporting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.database.schema import AinuUnit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = REPO_ROOT / "config" / "sources_catalog.json"


@dataclass(frozen=True)
class SourceMetadata:
    source_id: str
    title: str
    citation: str
    dialect: str
    period: str
    script_original: str
    orthography_system: str
    text_license: str
    annotation_license: str
    redistribution_allowed: bool
    license_verified: bool
    license_verified_date: str
    provenance_url: str
    notes: str


class LicenseGate:
    """Enforces source provenance and license verification prior to publication."""

    def __init__(self, catalog_path: Path = DEFAULT_CATALOG_PATH) -> None:
        self.catalog_path = catalog_path
        raw: dict[str, Any] = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.catalog_version: str = raw["catalog_version"]
        self.sources: dict[str, SourceMetadata] = {}
        for sid, entry in raw["sources"].items():
            self.sources[sid] = SourceMetadata(
                source_id=entry["source_id"],
                title=entry["title"],
                citation=entry["citation"],
                dialect=entry["dialect"],
                period=entry["period"],
                script_original=entry["script_original"],
                orthography_system=entry["orthography_system"],
                text_license=entry["text_license"],
                annotation_license=entry["annotation_license"],
                redistribution_allowed=bool(entry["redistribution_allowed"]),
                license_verified=bool(entry["license_verified"]),
                license_verified_date=entry.get("license_verified_date", ""),
                provenance_url=entry.get("provenance_url", ""),
                notes=entry.get("notes", ""),
            )

    def get(self, source_id: str) -> SourceMetadata:
        if source_id not in self.sources:
            raise KeyError(f"Unregistered source_id '{source_id}' in {self.catalog_path}")
        return self.sources[source_id]

    def is_redistributable(self, source_id: str) -> bool:
        meta = self.get(source_id)
        return meta.license_verified and meta.redistribution_allowed

    def filter_redistributable(self, units: list[AinuUnit]) -> tuple[list[AinuUnit], dict[str, int]]:
        """Partition units into publishable records vs. license-blocked counts per source_id."""
        allowed: list[AinuUnit] = []
        blocked: dict[str, int] = {}
        for u in units:
            if self.is_redistributable(u.source_id):
                allowed.append(u)
            else:
                blocked[u.source_id] = blocked.get(u.source_id, 0) + 1
        return allowed, blocked


class SourceConnector(Protocol):
    """Protocol implemented by every Ainu corpus source connector."""

    source_id: str

    def load_units(self) -> list[AinuUnit]:
        """Parse source files and return validated 5-layer AinuUnit records."""
        ...
