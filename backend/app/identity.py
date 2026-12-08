from __future__ import annotations

from dataclasses import dataclass


class IdentityCorrectionError(ValueError):
    pass


@dataclass(frozen=True)
class IdentityCorrection:
    tracker_id: int
    corrected_id: int
    effective_from_frame: int


def validate_correction(
    correction: IdentityCorrection,
    current_identity_id: int,
) -> None:
    if correction.tracker_id < 1 or correction.corrected_id < 1:
        raise IdentityCorrectionError("Track IDs must be positive integers.")
    if correction.corrected_id == current_identity_id:
        raise IdentityCorrectionError(
            "The corrected ID must differ from the current identity."
        )
    if correction.effective_from_frame < 0:
        raise IdentityCorrectionError("The effective frame must be non-negative.")
