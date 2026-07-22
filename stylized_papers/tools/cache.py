"""Version-aware cache compatibility for v2 classification stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CacheStatus(str, Enum):
    VALID = "valid"
    REEXTRACT = "reextract"
    RECLASSIFY = "reclassify"


@dataclass(frozen=True)
class CacheMetadata:
    schema_version: str
    classifier_version: str
    parser_version: str
    rubric_version: str
    judge_config: dict[str, Any]
    input_fingerprint: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CacheMetadata":
        required = {
            "schema_version",
            "classifier_version",
            "parser_version",
            "rubric_version",
            "judge_config",
            "input_fingerprint",
        }
        missing = required - raw.keys()
        if missing:
            raise ValueError(f"cache metadata missing keys: {sorted(missing)}")
        return cls(**{key: raw[key] for key in required})


def cache_status(
    saved: CacheMetadata | dict[str, Any] | None,
    current: CacheMetadata,
) -> CacheStatus:
    """Return the minimum stage that must be recomputed."""
    if saved is None:
        return CacheStatus.REEXTRACT
    if isinstance(saved, dict):
        try:
            saved = CacheMetadata.from_dict(saved)
        except (TypeError, ValueError):
            return CacheStatus.REEXTRACT

    if (
        saved.schema_version != current.schema_version
        or saved.parser_version != current.parser_version
        or saved.input_fingerprint != current.input_fingerprint
    ):
        return CacheStatus.REEXTRACT
    if (
        saved.classifier_version != current.classifier_version
        or saved.rubric_version != current.rubric_version
        or saved.judge_config != current.judge_config
    ):
        return CacheStatus.RECLASSIFY
    return CacheStatus.VALID
