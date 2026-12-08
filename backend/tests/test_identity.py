import pytest

from app.identity import (
    IdentityCorrection,
    IdentityCorrectionError,
    validate_correction,
)


def test_validates_identity_correction_against_current_identity() -> None:
    correction = IdentityCorrection(
        tracker_id=7,
        corrected_id=3,
        effective_from_frame=5,
    )

    validate_correction(correction, current_identity_id=7)


def test_rejects_noop_and_non_positive_identity_corrections() -> None:
    with pytest.raises(IdentityCorrectionError):
        validate_correction(
            IdentityCorrection(7, 7, 5),
            current_identity_id=7,
        )

    with pytest.raises(IdentityCorrectionError):
        validate_correction(
            IdentityCorrection(7, 0, 5),
            current_identity_id=7,
        )
