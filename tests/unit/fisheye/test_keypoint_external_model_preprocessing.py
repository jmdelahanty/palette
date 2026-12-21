"""External-program (TailCycleNet) keypoint model preprocessing.

The TailCycleNet producer is not on this branch; its preprocessing reference is
built inline with :class:`KeypointPreprocessingReference` using the document
keys this resolver requires.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import fisheye.shared.keypoint_coordinate_publication as publication_module
import fisheye.shared.zarr.coordinate_successor_authority as successor_authority_module
import fisheye.shared.zarr.sealed_geometry_crop_profile as sealed_crop_module
from fisheye.shared.keypoint_coordinate_publication import (
    KEYPOINT_COORDINATE_CONTEXT_ATTR,
    KeypointCoordinatePublicationError,
    load_persisted_keypoint_coordinate_context,
    prepare_keypoint_coordinate_context,
)
from fisheye.shared.keypoint_preprocessing_runtime import (
    EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION,
    EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT,
    ExternalProgramStagedFrameStatement,
    UltralyticsSubmittedInputStatement,
    resolve_keypoint_model_preprocessing,
    resolve_keypoint_preprocessing_runtime,
)
from fisheye.shared.model_input_transform import ModelInputTransform
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_run_completion import mark_run_complete
from tests.unit.fisheye.test_directed_transform_chain import FakeArray, FakeGroup
from tests.unit.fisheye.test_keypoint_coordinate_publication import (
    _artifact,
    _fixture,
    _RootRegistry,
)
from tests.unit.fisheye.test_keypoint_model_preprocessing_preservation import (
    load_golden,
    preservation_preprocessing_reference,
)

EXPECTED_MODEL_PREPROCESSING_FIELDS = {
    "implementation",
    "preprocessing_profile_id",
    "preprocessing_profile_version",
    "preprocessing_input_mode",
    "model_input_frame_role",
    "staged_frame_dtype",
    "staged_frame_value_range",
    "staged_frame_shape_hw",
    "staged_pixel_value_mapping",
    "matches_roi_pixel_contract",
    "staged_frame_channel_semantics",
    "box_prompt",
    "program_internal_preprocessing",
    "result_coordinate_contract",
    "result_pixel_convention",
    "direction_used_for_input",
    "persisted_transform_direction",
    "policy",
    "model_frame_ref",
    "model_frame_sha256",
    "inverse_transform_ref",
    "inverse_transform_sha256",
    "matrix",
}


def _identity(size: int) -> ModelInputTransform:
    return ModelInputTransform(
        name="identity",
        native_height=size,
        native_width=size,
        model_height=size,
        model_width=size,
    )


def _tailcyclenet_document(size: int = 40) -> dict[str, Any]:
    return {
        "source_pixel_dtype": "|u1",
        "source_pixel_shape": [2, size, size],
        "source_pixel_contract": None,
        "cache_manifest_sha256": "1" * 64,
        "cache_payload_sha256": "2" * 64,
        "roi_provider": None,
        "model_input_pixels": {
            "mapping": "limited_to_full_stretch_v1",
            "formula": "clip(round((y - 16) * 255 / 219), 0, 255)",
            "applied_by": "palette_before_staging",
            "matches_roi_pixel_contract": False,
            "staged_input": {"kind": "fixture"},
        },
        "program_decoded_channels": "rgb24_three_equal_channels",
        "box_prompt": "whole_crop",
        "staged_frame_to_roi_transform": _identity(size).to_attrs(),
        "result_coordinate_contract": EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT,
        "result_pixel_convention": "inherited_from_palette_training_labels_v1",
        "row_score": "min_head_visibility_v1",
        "tailcyclenet": {"version": "0.6.3", "commit": "6f39088"},
        "command": ["tcn", "infer"],
        "coordinate_contract_mode": "legacy_noncanonical",
    }


def _tailcyclenet_reference(
    document: dict[str, Any] | None = None,
    *,
    profile_id: str = "tailcyclenet_flat_cache_v1",
    profile_version: int = 1,
    input_mode: str = "flat_bin_node_scratch",
) -> KeypointPreprocessingReference:
    return KeypointPreprocessingReference(
        profile_id=profile_id,
        profile_version=profile_version,
        input_mode=input_mode,
        document=_tailcyclenet_document() if document is None else document,
    )


def _prepare_tailcyclenet(monkeypatch: pytest.MonkeyPatch):
    root, run, _crop, _roi = _fixture(monkeypatch)
    transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference()
    )
    context = prepare_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        crop_path="crop_runs/c1",
        model_input_transform=transform,
        model_preprocessing=statement,
        model_artifact=_artifact(),
    )
    return root, run, context


def _restamp(run: Any, record: dict[str, Any]) -> None:
    """Replace the context with a self-consistent digest (semantic tamper)."""

    run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR] = record
    run.attrs[f"{KEYPOINT_COORDINATE_CONTEXT_ATTR}_sha256"] = canonical_json_sha256(
        record
    )


def _reload_running(root: Any) -> Any:
    return publication_module._load_persisted_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        require_complete=False,
        expected_selector_eligible=False,
    )


# --- resolver ---------------------------------------------------------------


def test_tailcyclenet_reference_resolves_to_identity_staged_frame_statement() -> None:
    transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference()
    )

    assert transform.to_attrs() == _identity(40).to_attrs()
    assert statement == ExternalProgramStagedFrameStatement(
        preprocessing_profile_id="tailcyclenet_flat_cache_v1",
        preprocessing_profile_version=1,
        preprocessing_input_mode="flat_bin_node_scratch",
        staged_frame_shape_hw=(40, 40),
        result_pixel_convention="inherited_from_palette_training_labels_v1",
    )
    assert statement.matches_roi_pixel_contract is False
    assert statement.context_schema_version == 3


def test_tailcyclenet_shape_follows_source_pixel_shape_not_a_fixed_size() -> None:
    transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference(_tailcyclenet_document(size=384))
    )
    assert transform.native_shape == (384, 384)
    assert statement.staged_frame_shape_hw == (384, 384)


def test_existing_profiles_still_resolve_to_ultralytics_statements() -> None:
    for name, mode in (
        ("ordinary_numpy_list", "numpy-list"),
        ("ordinary_tensor", "tensor"),
        ("direct_hybrid", "numpy-list"),
    ):
        _transform, statement = resolve_keypoint_model_preprocessing(
            preservation_preprocessing_reference(name)
        )
        assert statement == UltralyticsSubmittedInputStatement(mode)


def test_submitted_mode_resolver_refuses_external_program_profile() -> None:
    with pytest.raises(ValueError, match="no submitted model input mode"):
        resolve_keypoint_preprocessing_runtime(_tailcyclenet_reference())


def _mutated(**changes: Any) -> dict[str, Any]:
    document = _tailcyclenet_document()
    for dotted, value in changes.items():
        target = document
        *parents, leaf = dotted.split("__")
        for parent in parents:
            target = target[parent]
        if value is _DELETE:
            del target[leaf]
        else:
            target[leaf] = value
    return document


_DELETE = object()


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (_mutated(staged_frame_to_roi_transform=_DELETE), "lacks staged_frame_to_roi_transform"),
        (
            _mutated(
                staged_frame_to_roi_transform=ModelInputTransform(
                    name="pad_to_size",
                    native_height=40,
                    native_width=40,
                    model_height=48,
                    model_width=48,
                    pad_top=4,
                    pad_bottom=4,
                    pad_left=4,
                    pad_right=4,
                ).to_attrs()
            ),
            "must be the identity",
        ),
        (
            _mutated(staged_frame_to_roi_transform=_identity(48).to_attrs()),
            "must be the identity on the source pixel shape",
        ),
        (
            _mutated(
                staged_frame_to_roi_transform={
                    **_identity(40).to_attrs(),
                    "extra": 1,
                }
            ),
            None,
        ),
        (_mutated(result_coordinate_contract=_DELETE), "result-coordinate statement"),
        (
            _mutated(result_coordinate_contract="ultralytics_result_xy_postprocessed_to_submitted_input_px_v1"),
            "result-coordinate statement",
        ),
        (_mutated(result_pixel_convention=_DELETE), "result_pixel_convention"),
        (_mutated(result_pixel_convention="pixel_center"), "result_pixel_convention"),
        (_mutated(result_pixel_convention="continuous"), "result_pixel_convention"),
        (
            _mutated(model_input_pixels__matches_roi_pixel_contract=True),
            "matches_roi_pixel_contract false",
        ),
        (
            _mutated(model_input_pixels__matches_roi_pixel_contract=_DELETE),
            "matches_roi_pixel_contract false",
        ),
        (_mutated(model_input_pixels__mapping="identity_v1"), "pixel mapping"),
        (_mutated(model_input_pixels__formula="y"), "pixel mapping"),
        (_mutated(box_prompt="detector_box"), "whole-crop box prompt"),
        (_mutated(box_prompt=_DELETE), "whole-crop box prompt"),
        (_mutated(program_decoded_channels="gray8"), "program_decoded_channels"),
        (_mutated(coordinate_contract_mode="canonical_v2"), "coordinate contract"),
        (_mutated(source_pixel_shape=[40, 40]), "uint8 \\[N, H, W\\]"),
        (_mutated(source_pixel_dtype="<f4"), "uint8 \\[N, H, W\\]"),
        (
            _mutated(model_input_transform=_identity(40).to_attrs()),
            "carries Ultralytics runtime fields",
        ),
        (_mutated(model_input_mode="numpy-list"), "carries Ultralytics runtime fields"),
    ],
)
def test_tailcyclenet_resolver_refusals(
    document: dict[str, Any], message: str | None
) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_keypoint_model_preprocessing(_tailcyclenet_reference(document))


def test_tailcyclenet_resolver_refuses_wrong_profile_version_and_input_mode() -> None:
    with pytest.raises(ValueError, match="profile version is unsupported"):
        resolve_keypoint_model_preprocessing(_tailcyclenet_reference(profile_version=2))
    with pytest.raises(ValueError, match="input mode"):
        resolve_keypoint_model_preprocessing(_tailcyclenet_reference(input_mode="numpy_list"))


@pytest.mark.parametrize(
    "key",
    [
        "staged_frame_to_roi_transform",
        "result_pixel_convention",
        "result_coordinate_contract",
        "program_decoded_channels",
    ],
)
def test_ultralytics_profile_carrying_external_fields_is_refused(key: str) -> None:
    reference = preservation_preprocessing_reference("ordinary_numpy_list")
    document = {**reference.document, key: _tailcyclenet_document()[key]}
    with pytest.raises(ValueError, match="carries external-program fields"):
        resolve_keypoint_model_preprocessing(
            KeypointPreprocessingReference(
                profile_id=reference.profile_id,
                profile_version=reference.profile_version,
                input_mode=reference.input_mode,
                document=document,
            )
        )


def test_ultralytics_profile_carrying_generic_box_prompt_is_not_newly_refused() -> None:
    reference = preservation_preprocessing_reference("ordinary_numpy_list")
    widened = KeypointPreprocessingReference(
        profile_id=reference.profile_id,
        profile_version=reference.profile_version,
        input_mode=reference.input_mode,
        document={**reference.document, "box_prompt": "whole_crop"},
    )
    assert resolve_keypoint_model_preprocessing(
        widened
    ) == resolve_keypoint_model_preprocessing(reference)


def test_unknown_profile_is_still_refused_as_before() -> None:
    unknown = KeypointPreprocessingReference(
        profile_id="some_other_program_v1",
        profile_version=1,
        input_mode="flat_bin_node_scratch",
        document={
            key: value
            for key, value in _tailcyclenet_document().items()
            if key
            not in {
                "staged_frame_to_roi_transform",
                "result_pixel_convention",
                "result_coordinate_contract",
                "program_decoded_channels",
                "box_prompt",
            }
        },
    )
    with pytest.raises(ValueError, match="lacks model_input_transform"):
        resolve_keypoint_model_preprocessing(unknown)
    with pytest.raises(ValueError, match="lacks model_input_transform"):
        resolve_keypoint_preprocessing_runtime(unknown)


# --- the persisted context ---------------------------------------------------


def test_tailcyclenet_context_round_trips_with_exact_field_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, run, context = _prepare_tailcyclenet(monkeypatch)

    record = run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR]
    assert record["schema_version"] == 3
    model = record["model_preprocessing"]
    assert set(model) == EXPECTED_MODEL_PREPROCESSING_FIELDS
    assert model["implementation"] == EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION
    assert model["preprocessing_profile_id"] == "tailcyclenet_flat_cache_v1"
    assert model["preprocessing_profile_version"] == 1
    assert model["staged_frame_shape_hw"] == [40, 40]
    assert model["matches_roi_pixel_contract"] is False
    assert model["result_pixel_convention"] == "inherited_from_palette_training_labels_v1"
    assert model["policy"]["name"] == "identity"
    assert not any("ultralytics" in str(value) for value in model.values())
    assert not any(key.startswith("submitted_") for key in model)
    assert context.preprocessing_input_mode is None
    assert type(context.model_preprocessing) is ExternalProgramStagedFrameStatement

    # Everything outside model_preprocessing has the Ultralytics golden shape.
    golden = load_golden("direct_hybrid")["context"]
    assert set(record) == set(golden)

    # Identity frame mechanics: staged-frame xy are ROI xy.
    points = np.asarray([[1.5, 2.25]], dtype="<f8")
    np.testing.assert_array_equal(
        publication_module.model_input_batch_to_roi(
            points, context=context, output_dtype=np.float64
        ),
        points,
    )

    run.attrs["coordinate_contract"] = "canonical_v2"
    run.attrs["stage_selector_eligible"] = True
    mark_run_complete(run)
    reloaded = load_persisted_keypoint_coordinate_context(root, "keypoints_runs/k1")
    assert reloaded.context_record.record == record
    assert reloaded.model_preprocessing == context.model_preprocessing


def test_tailcyclenet_statement_shape_must_match_roi_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _run, _crop, _roi = _fixture(monkeypatch)
    transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference(_tailcyclenet_document(size=48))
    )
    with pytest.raises(KeypointCoordinatePublicationError, match="native extent differs"):
        prepare_keypoint_coordinate_context(
            root,
            "keypoints_runs/k1",
            crop_path="crop_runs/c1",
            model_input_transform=transform,
            model_preprocessing=statement,
            model_artifact=_artifact(),
        )


def test_prepare_refuses_statement_and_transform_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _run, _crop, _roi = _fixture(monkeypatch)
    _transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference()
    )
    padded = ModelInputTransform(
        name="pad_to_size",
        native_height=40,
        native_width=40,
        model_height=48,
        model_width=48,
        pad_top=4,
        pad_bottom=4,
        pad_left=4,
        pad_right=4,
    )
    with pytest.raises(KeypointCoordinatePublicationError, match="identity transform"):
        prepare_keypoint_coordinate_context(
            root,
            "keypoints_runs/k1",
            crop_path="crop_runs/c1",
            model_input_transform=padded,
            model_preprocessing=statement,
            model_artifact=_artifact(),
        )
    with pytest.raises(KeypointCoordinatePublicationError, match="exactly one"):
        prepare_keypoint_coordinate_context(
            root,
            "keypoints_runs/k1",
            crop_path="crop_runs/c1",
            model_input_transform=_identity(40),
            model_preprocessing=statement,
            preprocessing_input_mode="numpy-list",
            model_artifact=_artifact(),
        )
    with pytest.raises(KeypointCoordinatePublicationError, match="statement is required"):
        prepare_keypoint_coordinate_context(
            root,
            "keypoints_runs/k1",
            crop_path="crop_runs/c1",
            model_input_transform=_identity(40),
            model_preprocessing={"implementation": "x"},
            model_artifact=_artifact(),
        )


_TAMPER_VALUES: dict[str, Any] = {
    "implementation": "palette.keypoint_external_program_staged_frames.v2",
    "preprocessing_profile_id": "yolo_pose_flat_cache_v1",
    "preprocessing_profile_version": 2,
    "preprocessing_input_mode": "numpy-list",
    "model_input_frame_role": "detector_model_input",
    "staged_frame_dtype": "float32",
    "staged_frame_value_range": "closed_0_1",
    "staged_frame_shape_hw": [48, 48],
    "staged_pixel_value_mapping": "identity_v1",
    "matches_roi_pixel_contract": True,
    "staged_frame_channel_semantics": "luma_repeated_to_three_rgb_channels_v1",
    "box_prompt": "detector_box",
    "program_internal_preprocessing": "palette_controlled",
    "result_coordinate_contract": (
        "ultralytics_result_xy_postprocessed_to_submitted_input_px_v1"
    ),
    "result_pixel_convention": "pixel_center",
    "direction_used_for_input": "roi_local_px_to_detector_model_input_px",
    "persisted_transform_direction": "detector_model_input_px_to_roi_local_px",
    "policy": _identity(48).to_attrs(),
    "model_frame_ref": "/elsewhere@pixel_frame_authority",
    "model_frame_sha256": "0" * 64,
    "inverse_transform_ref": "/elsewhere@directed_transform_v2",
    "inverse_transform_sha256": "0" * 64,
    "matrix": {"array_ref": "/elsewhere", "array_values_sha256": "0" * 64},
}


def test_tamper_table_covers_every_persisted_field() -> None:
    assert set(_TAMPER_VALUES) == EXPECTED_MODEL_PREPROCESSING_FIELDS


@pytest.mark.parametrize("field", sorted(EXPECTED_MODEL_PREPROCESSING_FIELDS))
def test_tampered_external_program_record_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    root, run, _context = _prepare_tailcyclenet(monkeypatch)
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    record["model_preprocessing"][field] = _TAMPER_VALUES[field]
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError):
        _reload_running(root)


@pytest.mark.parametrize("mode", ["delete", "extra"])
def test_external_program_record_field_set_is_exact(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    root, run, _context = _prepare_tailcyclenet(monkeypatch)
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    if mode == "delete":
        del record["model_preprocessing"]["program_internal_preprocessing"]
    else:
        record["model_preprocessing"]["submitted_input_mode"] = "numpy-list"
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError):
        _reload_running(root)


def test_external_program_record_with_schema_version_2_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, run, _context = _prepare_tailcyclenet(monkeypatch)
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    record["schema_version"] = 2
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError, match="differs from exact live"):
        _reload_running(root)


def test_ultralytics_record_with_schema_version_3_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, run, _crop, _roi = _fixture(monkeypatch)
    transform, statement = resolve_keypoint_model_preprocessing(
        preservation_preprocessing_reference("ordinary_numpy_list")
    )
    prepare_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        crop_path="crop_runs/c1",
        model_input_transform=transform,
        model_preprocessing=statement,
        model_artifact=_artifact(),
    )
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    # The statement path writes exactly the historical golden bytes.
    assert record == load_golden("ordinary_numpy_list")["context"]
    record["schema_version"] = 3
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError, match="differs from exact live"):
        _reload_running(root)


def test_ultralytics_record_relabelled_as_external_program_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, run, _crop, _roi = _fixture(monkeypatch)
    prepare_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        crop_path="crop_runs/c1",
        model_input_transform=_identity(40),
        preprocessing_input_mode="numpy-list",
        model_artifact=_artifact(),
    )
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    record["model_preprocessing"]["implementation"] = (
        EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION
    )
    record["schema_version"] = 3
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError, match="external-program"):
        _reload_running(root)


def test_external_program_record_relabelled_as_ultralytics_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, run, _context = _prepare_tailcyclenet(monkeypatch)
    record = copy.deepcopy(run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR])
    record["model_preprocessing"]["implementation"] = (
        "palette.keypoint_model_input_preparation.v1"
    )
    record["schema_version"] = 2
    _restamp(run, record)
    with pytest.raises(KeypointCoordinatePublicationError, match="unsupported submitted input mode"):
        _reload_running(root)


# --- persisted successor reader --------------------------------------------


def _sealed_successor_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    persisted_model_preprocessing: dict[str, Any] | None,
) -> tuple[Any, Any, dict[str, object], object]:
    """Minimal persisted-successor world (mirrors the direct-hybrid reader test)."""

    token = object()
    root = _RootRegistry(token)
    successor = root.register(
        FakeGroup(path="keypoints_runs/successor", archive_token=token)
    )
    source = root.register(FakeGroup(path="keypoints_runs/source", archive_token=token))
    for name, values in {
        "source_crop_row_ids": np.asarray([0], dtype="<i8"),
        "instance_key": np.asarray([10], dtype="<u8"),
        "source_acquisition_frame_index": np.asarray([0], dtype="<i8"),
        "source_crop_row_signature": np.zeros((1, 32), dtype="uint8"),
    }.items():
        source.children[name] = FakeArray(
            values,
            path=f"keypoints_runs/source/{name}",
            archive_token=token,
        )
    source_manifest = {
        "payload_digest": "1" * 64,
        "payload": {
            "logical_content": {"digest": "2" * 64},
            "preprocessing": _tailcyclenet_reference().as_manifest(),
            "source_crop_snapshot": {"run_path": "crop_runs/crop"},
        },
    }
    source.attrs["run_manifest"] = source_manifest
    if persisted_model_preprocessing is not None:
        successor.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR] = {
            "model_preprocessing": persisted_model_preprocessing
        }

    crop_evidence = {"source_run_path": "keypoints_runs/source"}
    padded = SimpleNamespace(
        record_ref="/successor@padded",
        record_sha256="3" * 64,
        record={"source_crop_adapter": crop_evidence},
    )
    bbox = SimpleNamespace(record_ref="/successor@bbox", record_sha256="4" * 64)
    records = {
        "coordinate_successor_padded_crop_lineage": padded,
        "coordinate_successor_historical_crop_adapter": SimpleNamespace(
            record=crop_evidence
        ),
        sealed_crop_module.SEALED_GEOMETRY_BBOX_NORMALIZATION_ATTR: bbox,
    }
    authority = {
        "payload": {
            "coordinate_records": {
                "padded_crop_lineage": {
                    "record_ref": padded.record_ref,
                    "record_sha256": padded.record_sha256,
                },
                "historical_bbox_normalization": {
                    "record_ref": bbox.record_ref,
                    "record_sha256": bbox.record_sha256,
                },
            },
            "source": {
                "family": "keypoints_runs",
                "run_path": "keypoints_runs/source",
                "manifest_payload_digest": source_manifest["payload_digest"],
                "manifest_document_digest": canonical_json_sha256(source_manifest),
                "logical_content_digest": "2" * 64,
            },
        }
    }
    bound = SimpleNamespace(as_record=lambda: crop_evidence)
    observed: dict[str, object] = {}
    monkeypatch.setattr(
        successor_authority_module,
        "load_coordinate_successor_authority",
        lambda *_args, **_kwargs: authority,
    )
    monkeypatch.setattr(
        publication_module,
        "bind_persisted_coordinate_record",
        lambda _run, *, attr_name: records[attr_name],
    )
    monkeypatch.setattr(
        "fisheye.shared.zarr.keypoint_manifest.validate_keypoint_run_manifest",
        lambda _manifest: (),
    )
    monkeypatch.setattr(
        publication_module,
        "archive_identity",
        lambda _root: SimpleNamespace(kind="local_store_root", key=("/archive",)),
    )

    def bind_source(**kwargs: object) -> object:
        observed["transform"] = kwargs["model_input_transform"]
        return bound

    monkeypatch.setattr(
        sealed_crop_module, "bind_sealed_geometry_crop_successor_source", bind_source
    )
    monkeypatch.setattr(
        sealed_crop_module,
        "load_sealed_geometry_bbox_normalization_from_successor",
        lambda binding, **_kwargs: binding,
    )
    return root, successor, observed, bound


def _statement_fields() -> dict[str, Any]:
    _transform, statement = resolve_keypoint_model_preprocessing(
        _tailcyclenet_reference()
    )
    return statement.statement_fields()


def test_persisted_successor_reader_resolves_tailcyclenet_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, successor, observed, bound = _sealed_successor_world(
        monkeypatch, persisted_model_preprocessing=_statement_fields()
    )
    assert (
        publication_module._load_persisted_sealed_crop_successor_binding(
            root, successor, run_path="keypoints_runs/successor"
        )
        is bound
    )
    assert observed["transform"].to_attrs() == _identity(40).to_attrs()


@pytest.mark.parametrize("persisted", [None, "tampered"])
def test_persisted_successor_reader_refuses_context_statement_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    persisted: str | None,
) -> None:
    fields = None
    if persisted == "tampered":
        fields = {**_statement_fields(), "box_prompt": "detector_box"}
    root, successor, _observed, _bound = _sealed_successor_world(
        monkeypatch, persisted_model_preprocessing=fields
    )
    with pytest.raises(
        KeypointCoordinatePublicationError,
        match="differs from the sealed source preprocessing",
    ):
        publication_module._load_persisted_sealed_crop_successor_binding(
            root, successor, run_path="keypoints_runs/successor"
        )
