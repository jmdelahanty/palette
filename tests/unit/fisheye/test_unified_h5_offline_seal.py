"""A Citrus offline seal is never admitted (agent-contracts ac#144, 0af4ca51).

The status check already refuses the sealed witness (session_status FAILED).
The empty-group case shows the seal refusal does work of its own: the pinned
COMPLETE ``base`` fixture with an empty offline seal group is admitted by every
other gate, and only this check refuses it. The real seal group and a dangling
link are also refused by later gates (dependency graph, internal links); those
cases pin that admission reports the seal first.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import h5py
import pytest

from fisheye.shared.unified_h5 import UnifiedH5ContractError, validate_unified_h5_artifact
from fisheye.shared.unified_h5.integrity import (
    OFFLINE_SEAL,
    refuse_offline_seal,
    validate_internal_integrity,
)
from tests.unit.fisheye.unified_h5_fixtures import (
    emit_fixture,
    receipt_for,
    synthetic_receipt_for_mutated_test_file,
)

SEAL_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "citrus_offline_seal_v1"
# Inner H5 sha256 from the ac#144 fixtures README (Citrus bc241a4).
INNER = {
    "pre_seal": "8c6d49d8ac8f7c5fc02cc7ad4397507321c55577bee9b645ce609043934594cb",
    "sealed": "39f75d76c426843162db9b32b7204d3baf123a851248fbb90292a21a635262b6",
}
REFUSAL = "unified_offline_seal_not_admitted"


def _witness(tmp_path: Path, name: str) -> Path:
    data = gzip.decompress((SEAL_FIXTURES / f"{name}.h5.gz").read_bytes())
    assert hashlib.sha256(data).hexdigest() == INNER[name]
    path = tmp_path / f"{name}.h5"
    path.write_bytes(data)
    return path


def _admit(path: Path, receipt: dict):
    with h5py.File(path, "r") as h5:
        return validate_unified_h5_artifact(h5, source_h5=path, finalization_receipt=receipt)


def _marked_base(tmp_path: Path, mark) -> Path:
    """The COMPLETE base fixture with ``mark`` applied, under a test reseal."""

    path = emit_fixture(tmp_path / "marked", "base")
    with h5py.File(path, "r+") as h5:
        mark(h5)
    return path


def test_the_sealed_witness_is_refused_by_the_seal_check_first(tmp_path):
    path = _witness(tmp_path, "sealed")
    with h5py.File(path, "r") as h5:
        assert h5["/metadata/session"].attrs["session_status"] == "FAILED"
        assert h5[OFFLINE_SEAL].attrs["schema_id"] == "citrus.offline_seal"
        # Both checks fire; admission reports the seal, the more specific reason.
        with pytest.raises(UnifiedH5ContractError, match="unified_session_not_complete"):
            validate_internal_integrity(h5)
    with pytest.raises(UnifiedH5ContractError, match=REFUSAL):
        _admit(path, receipt_for("base"))


def test_the_pre_seal_witness_does_not_trip_the_seal_check(tmp_path):
    path = _witness(tmp_path, "pre_seal")
    with h5py.File(path, "r") as h5:
        assert h5["/metadata/session"].attrs["session_status"] == "ACTIVE"
        refuse_offline_seal(h5)
        with pytest.raises(UnifiedH5ContractError, match="unified_session_not_complete"):
            validate_internal_integrity(h5)


def test_an_empty_seal_group_on_a_complete_file_is_refused(tmp_path):
    # Without the seal check every other gate admits this file: the status is
    # COMPLETE and an empty group adds no dataset to the dependency graph.
    path = _marked_base(tmp_path, lambda h5: h5["/metadata"].create_group("offline_seal"))
    receipt = synthetic_receipt_for_mutated_test_file(path, "base")
    with h5py.File(path, "r") as h5:
        assert h5["/metadata/session"].attrs["session_status"] == "COMPLETE"
        assert not h5[OFFLINE_SEAL].attrs and not h5[OFFLINE_SEAL].keys()
        validate_internal_integrity(h5)
    with pytest.raises(UnifiedH5ContractError, match=REFUSAL):
        _admit(path, receipt)


def test_the_real_seal_group_on_a_complete_file_is_refused_as_a_seal(tmp_path):
    sealed = _witness(tmp_path, "sealed")

    def copy_seal(h5):
        with h5py.File(sealed, "r") as source:
            source.copy(OFFLINE_SEAL, h5["/metadata"], name="offline_seal")

    path = _marked_base(tmp_path, copy_seal)
    with pytest.raises(UnifiedH5ContractError, match=REFUSAL):
        _admit(path, synthetic_receipt_for_mutated_test_file(path, "base"))


def test_a_dangling_seal_link_is_refused(tmp_path):
    path = _marked_base(
        tmp_path, lambda h5: h5["/metadata"].__setitem__("offline_seal", h5py.SoftLink("/nowhere"))
    )
    with pytest.raises(UnifiedH5ContractError, match=REFUSAL):
        _admit(path, synthetic_receipt_for_mutated_test_file(path, "base"))


def test_the_unmarked_base_is_still_admitted(tmp_path):
    path = emit_fixture(tmp_path, "base")
    assert not _admit(path, receipt_for("base")).selector_eligible
