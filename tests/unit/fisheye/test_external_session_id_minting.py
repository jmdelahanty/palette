"""The session id Palette mints for a recording that carries none.

docs/design/2026-12-24-external-orange-intake, section 4. The identity claim
gains one optional block, ``session_id_minting``, present only for a minted
session id. Every claim without it (every sealed recording) is byte for byte
what it was before the block existed; the pinned digests below were computed
with the identity module of commit ``61d51f257``, before the block was added.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from fisheye.shared.recording_import_receipt import (
    CURRENT_RECORDING_IMPORT_PRODUCER_ID,
    EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    RecordingImportReceiptError,
)
from fisheye.shared.source_recording_identity import (
    SESSION_ID_MINTING_ATTR,
    SESSION_ID_MINTING_KEYS,
    SESSION_ID_MINTING_PROFILE,
    SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID,
    SOURCE_RECORDING_IDENTITY_CLAIM_SOURCE_ROLES,
    SessionIdMinting,
    SourceRecordingIdentity,
    SourceRecordingIdentityClaim,
    SourceRecordingIdentityError,
    minted_session_id,
    recording_id_from_session_camera,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_bytes, canonical_json_sha256
from fisheye.utils.organize_transfer_recordings import build_transfer_organization_plan

REPO = Path(__file__).resolve().parents[3]
SEALED_FIXTURE = REPO / "tests/fixtures/recording_transfer_v2/encoded_rolling"
SERIAL = "2002743"
TABLE_SHA256 = "22756f785286095154c2203e10246b09d99ebf3a9844f99f0549bf7675bd1bab"

# camera id -> (claim_sha256, sha256 of the claim's canonical bytes, their
# length), from the sealed fixture at commit 61d51f257.
SEALED_CLAIMS_BEFORE_THE_BLOCK = {
    "02010093": (
        "dc8507a2a730036fc813cd92d35befab0580092bb2a626b916a9ebab571ba886",
        "0b359515d67e64020eb0630106922a99fb7adf7f6d7e9d3e440933881aef5d18",
        788,
    ),
    "02010094": (
        "df9d0cbefd2a60d642d07a68e9d096d7c72fdd66856005a858ddd18adc1e9f06",
        "589fd5fffa47374fd4aa723ed47ba50dda80af28176f9178bc9372ccf6e1f3ed",
        788,
    ),
}


def _external_identity(serial: str = SERIAL, table_sha256: str = TABLE_SHA256) -> dict:
    session = minted_session_id(camera_serial=serial, frame_table_sha256=table_sha256)
    return {
        "source_recording_identity_profile": "palette.source_recording_identity.v2",
        "recording_id": recording_id_from_session_camera(session_uuid=session, camera_id=serial),
        "session_uuid": session,
        "camera_id": serial,
        "recording_id_mapping_profile": "palette.source_recording_id.session_camera_sha256.v1",
        SESSION_ID_MINTING_ATTR: {
            "profile": SESSION_ID_MINTING_PROFILE,
            "camera_serial": serial,
            "frame_table_sha256": table_sha256,
        },
    }


# ------------------------------------------------------------ the sealed route is unchanged


def test_a_sealed_recording_s_claim_is_byte_for_byte_what_it_was(tmp_path: Path) -> None:
    plan = build_transfer_organization_plan(
        SEALED_FIXTURE, destination_root=tmp_path / "recordings"
    )
    seen = {}
    for parent in plan["parents"]:
        identity = SourceRecordingIdentity.from_mapping(parent["identity"])
        assert identity.session_id_minting is None
        claim = SourceRecordingIdentityClaim.create(identity)
        payload = canonical_json_bytes(claim.as_dict())
        seen[identity.camera_id] = (
            claim.claim_sha256, hashlib.sha256(payload).hexdigest(), len(payload),
        )
        # The grammar a sealed claim is written in has no new key anywhere.
        assert set(claim.as_dict()) == {
            "schema_id", "canonicalization", "identity", "verified_source_roles",
            "root_classification", "claim_sha256",
        }
        assert set(claim.as_dict()["identity"]) == set(parent["identity"])
        assert SESSION_ID_MINTING_ATTR not in identity.manifest_fields()
        assert SESSION_ID_MINTING_ATTR not in identity.analysis_root_fields()
        assert SourceRecordingIdentityClaim.from_mapping(json.loads(payload)) == claim
    assert seen == SEALED_CLAIMS_BEFORE_THE_BLOCK


def test_the_claim_schema_and_source_roles_did_not_change() -> None:
    assert SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID == "palette.source_recording_identity_claim.v2"
    assert SOURCE_RECORDING_IDENTITY_CLAIM_SOURCE_ROLES == (
        "recording_manifest", "zarr_root_direct_metadata",
    )


# ------------------------------------------------------------ the minted id


def test_the_minting_profile_and_the_block_s_key_names_are_fixed() -> None:
    # A registry trigger reads $.session_id_minting.frame_table_sha256.
    assert SESSION_ID_MINTING_ATTR == "session_id_minting"
    assert SESSION_ID_MINTING_KEYS == ("profile", "camera_serial", "frame_table_sha256")
    assert SESSION_ID_MINTING_PROFILE == (
        "palette.external_session_id.camera_serial_frame_table_sha256.v1"
    )


def test_the_session_id_is_a_hash_of_the_serial_and_the_frame_table_checksum() -> None:
    expected = canonical_json_sha256(
        {
            "schema_id": SESSION_ID_MINTING_PROFILE,
            "camera_serial": SERIAL,
            "frame_table_sha256": TABLE_SHA256,
        }
    )
    minted = minted_session_id(camera_serial=SERIAL, frame_table_sha256=TABLE_SHA256)
    assert minted == f"external_session_{expected}"
    assert minted == minted_session_id(camera_serial=SERIAL, frame_table_sha256=TABLE_SHA256)
    # Another camera, or another table, is another session.
    assert minted != minted_session_id(camera_serial="2002744", frame_table_sha256=TABLE_SHA256)
    assert minted != minted_session_id(camera_serial=SERIAL, frame_table_sha256="0" * 64)


@pytest.mark.parametrize("value", ["", "abc", "A" * 64, "g" * 64, "0" * 63, None, 5])
def test_a_frame_table_checksum_must_be_64_lowercase_hex(value) -> None:
    with pytest.raises(SourceRecordingIdentityError, match="frame_table_sha256"):
        minted_session_id(camera_serial=SERIAL, frame_table_sha256=value)


def test_an_external_claim_states_the_minting_at_its_top_and_round_trips() -> None:
    identity = SourceRecordingIdentity.from_mapping(_external_identity())
    assert identity.session_id_minting == SessionIdMinting(
        SESSION_ID_MINTING_PROFILE, SERIAL, TABLE_SHA256
    )
    claim = SourceRecordingIdentityClaim.create(identity)
    document = json.loads(canonical_json_bytes(claim.as_dict()))

    assert document["schema_id"] == "palette.source_recording_identity_claim.v2"
    assert document[SESSION_ID_MINTING_ATTR] == {
        "profile": SESSION_ID_MINTING_PROFILE,
        "camera_serial": SERIAL,
        "frame_table_sha256": TABLE_SHA256,
    }
    # The block is the claim's, not the identity object's: a sealed claim and
    # an external one have the same identity keys.
    assert SESSION_ID_MINTING_ATTR not in document["identity"]
    assert set(document["identity"]) == {
        "source_recording_identity_profile", "recording_id", "session_uuid", "camera_id",
        "recording_id_mapping_profile",
    }
    assert document["verified_source_roles"] == ["recording_manifest", "zarr_root_direct_metadata"]
    assert SourceRecordingIdentityClaim.from_mapping(document) == claim
    # The manifest and the Zarr root state the block beside the identity.
    assert identity.manifest_fields()[SESSION_ID_MINTING_ATTR] == document[SESSION_ID_MINTING_ATTR]
    assert identity.analysis_root_fields()[SESSION_ID_MINTING_ATTR] == (
        document[SESSION_ID_MINTING_ATTR]
    )


def test_the_claim_digest_covers_the_block() -> None:
    claim = SourceRecordingIdentityClaim.create(
        SourceRecordingIdentity.from_mapping(_external_identity())
    )
    document = claim.as_dict()
    without = {key: value for key, value in document.items() if key != SESSION_ID_MINTING_ATTR}
    with pytest.raises(SourceRecordingIdentityError):
        SourceRecordingIdentityClaim.from_mapping(without)
    forged = {**document, SESSION_ID_MINTING_ATTR: {
        **document[SESSION_ID_MINTING_ATTR], "frame_table_sha256": "0" * 64,
    }}
    with pytest.raises(SourceRecordingIdentityError):
        SourceRecordingIdentityClaim.from_mapping(forged)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda block: {**block, "profile": "another.profile.v1"}, "profile is unsupported"),
        (lambda block: {**block, "camera_serial": "2002744"}, "is not the camera_id"),
        (lambda block: {**block, "frame_table_sha256": "0" * 64}, "does not match its declared"),
        (lambda block: {**block, "frame_table_sha256": "ABC"}, "64 lowercase hexadecimal"),
        (lambda block: {**block, "video_sha256": "0" * 64}, "must hold exactly"),
        (lambda block: {"profile": block["profile"]}, "must hold exactly"),
        (lambda block: "minted", "must hold exactly"),
    ],
)
def test_a_block_that_does_not_explain_the_session_id_is_refused(change, message) -> None:
    payload = _external_identity()
    payload[SESSION_ID_MINTING_ATTR] = change(payload[SESSION_ID_MINTING_ATTR])
    with pytest.raises(SourceRecordingIdentityError, match=message):
        SourceRecordingIdentity.from_mapping(payload)


def test_the_block_is_refused_inside_the_identity_object_and_as_null() -> None:
    claim = SourceRecordingIdentityClaim.create(
        SourceRecordingIdentity.from_mapping(_external_identity())
    ).as_dict()
    inside = {key: value for key, value in claim.items() if key != SESSION_ID_MINTING_ATTR}
    inside["identity"] = {**claim["identity"], SESSION_ID_MINTING_ATTR: claim[SESSION_ID_MINTING_ATTR]}
    with pytest.raises(SourceRecordingIdentityError, match="belongs at the top of the claim"):
        SourceRecordingIdentityClaim.from_mapping(inside)
    with pytest.raises(SourceRecordingIdentityError, match="never null"):
        SourceRecordingIdentityClaim.from_mapping({**claim, SESSION_ID_MINTING_ATTR: None})


def test_a_sealed_identity_cannot_borrow_the_block() -> None:
    """A producer-supplied session id is not a minted one: the block must
    explain the session id it stands beside."""

    plan_identity = {
        "source_recording_identity_profile": "palette.source_recording_identity.v2",
        "recording_id": recording_id_from_session_camera(
            session_uuid="synthetic-session", camera_id=SERIAL
        ),
        "session_uuid": "synthetic-session",
        "camera_id": SERIAL,
        "recording_id_mapping_profile": "palette.source_recording_id.session_camera_sha256.v1",
        SESSION_ID_MINTING_ATTR: _external_identity()[SESSION_ID_MINTING_ATTR],
    }
    with pytest.raises(SourceRecordingIdentityError, match="does not match its declared minting"):
        SourceRecordingIdentity.from_mapping(plan_identity)


# ------------------------------------------------------------ the receipt


def _receipt(producer_id: str, identity: dict) -> RecordingImportReceipt:
    return RecordingImportReceipt.create(
        producer_id=producer_id,
        producer_git_sha="0123456789abcdef0123456789abcdef01234567",
        config_sha256="1" * 64,
        target_relative_path="zarr/a_analysis.zarr",
        identity_claim=SourceRecordingIdentityClaim.create(
            SourceRecordingIdentity.from_mapping(identity)
        ),
        acquisition_ownership_ref="/analysis/acquisition_camera_frames/c@ownership",
        acquisition_ownership_sha256="2" * 64,
        acquisition_frame_ref="/analysis/acquisition_camera_frames/c@frame",
        acquisition_frame_sha256="3" * 64,
    )


def test_the_receipt_names_the_route_that_issued_it_and_carries_the_block() -> None:
    receipt = _receipt(EXTERNAL_RECORDING_IMPORT_PRODUCER_ID, _external_identity())
    document = json.loads(receipt.to_json_bytes())
    assert document["producer"]["id"] == "fisheye.intake.external_import.import_external"
    assert document["identity_claim"][SESSION_ID_MINTING_ATTR]["frame_table_sha256"] == TABLE_SHA256
    assert RecordingImportReceipt.from_json_bytes(receipt.to_json_bytes()) == receipt
    # The sealed route's producer id is unchanged and still accepted; any other
    # name is still refused.
    assert CURRENT_RECORDING_IMPORT_PRODUCER_ID == (
        "fisheye.utils.import_recording_analysis.process_recording_import"
    )
    with pytest.raises(RecordingImportReceiptError, match="current recording importer"):
        _receipt("fisheye.somewhere.else", _external_identity())
