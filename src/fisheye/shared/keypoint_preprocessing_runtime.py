"""Resolve immutable keypoint preprocessing into one observed runtime contract.

Keypoint publication profiles may encode their pixel-provider declaration and
their observed model runtime at different nesting levels.  Consumers must not
interpret those profiles independently: this module is the single resolver
used by both coordinate-successor publication and persisted coordinate reload.

Two model-preprocessing implementations exist.  The preprocessing *profile*
selects the implementation; the input-mode string never does.

* ``palette.keypoint_model_input_preparation.v1`` describes pixels Palette
  submitted to an Ultralytics model (every profile except the external-program
  one).  Its statement is :class:`UltralyticsSubmittedInputStatement`.
* ``palette.keypoint_external_program_staged_frames.v1`` describes frames
  Palette staged for a separate keypoint program (TailCycleNet).  Its statement
  is :class:`ExternalProgramStagedFrameStatement`.  It states what Palette did
  to the pixels and how the program's result coordinates relate to the native
  ROI grid, and explicitly does not describe the program's internal crop or
  resize.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Union

from fisheye.shared.keypoint_terminal_pixel_evidence import (
    DIRECT_HYBRID_TERMINAL_EVIDENCE_PROFILE,
)
from fisheye.shared.model_input_transform import (
    ModelInputTransform,
    model_input_transform_from_attrs,
)

ULTRALYTICS_MODEL_PREPROCESSING_IMPLEMENTATION = (
    "palette.keypoint_model_input_preparation.v1"
)
EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION = (
    "palette.keypoint_external_program_staged_frames.v1"
)

ULTRALYTICS_SUBMITTED_INPUT_MODES = frozenset({"numpy-list", "tensor"})

TAILCYCLENET_PREPROCESSING_PROFILE_ID = "tailcyclenet_flat_cache_v1"
TAILCYCLENET_PREPROCESSING_PROFILE_VERSION = 1
TAILCYCLENET_PREPROCESSING_INPUT_MODE = "flat_bin_node_scratch"
TAILCYCLENET_SOURCE_PIXEL_DTYPE = "|u1"
TAILCYCLENET_PIXEL_VALUE_MAPPING = "limited_to_full_stretch_v1"
TAILCYCLENET_PIXEL_VALUE_MAPPING_FORMULA = "clip(round((y - 16) * 255 / 219), 0, 255)"
TAILCYCLENET_PIXEL_VALUE_MAPPING_APPLIED_BY = "palette_before_staging"
TAILCYCLENET_PROGRAM_DECODED_CHANNELS = "rgb24_three_equal_channels"
TAILCYCLENET_BOX_PROMPT = "whole_crop"

EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY = "staged_frame_to_roi_transform"
EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT = (
    "external_program_result_xy_in_staged_frame_px_staged_frame_is_native_roi_grid_v1"
)
# The only admitted statement: result xy use the continuous pixel convention of
# the Palette keypoint labels the model was trained from (labels exported with
# whole-pixel crop offsets only).  Palette asserts no pixel-centre or
# pixel-corner reading of those labels here and applies no half-pixel shift.
EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTION_INHERITED = (
    "inherited_from_palette_training_labels_v1"
)
EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTIONS = frozenset(
    {EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTION_INHERITED}
)

_ULTRALYTICS_RUNTIME_DOCUMENT_KEYS = frozenset(
    {
        "model_input_transform",
        "model_input_mode",
        "model_input_stride",
        "model_input_contract",
        "model_input_runtime",
        "observed_runtime",
        "observed_input_mode_effective",
    }
)
# Keys that only an external-program document may carry.  ``box_prompt`` is
# deliberately absent: it is a generic name, and an existing sealed Ultralytics
# document must never become unreadable because it happens to carry it.
_EXTERNAL_PROGRAM_DOCUMENT_KEYS = frozenset(
    {
        EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY,
        "result_coordinate_contract",
        "result_pixel_convention",
        "program_decoded_channels",
    }
)
_MISSING = object()


def _exact_str(value: Any, admitted: frozenset[str], *, label: str) -> str:
    if type(value) is not str or value not in admitted:
        raise ValueError(f"{label} must be one of {sorted(admitted)!r}; got {value!r}.")
    return value


@dataclass(frozen=True)
class UltralyticsSubmittedInputStatement:
    """What Palette submitted to an Ultralytics keypoint model."""

    submitted_input_mode: str

    implementation: ClassVar[str] = ULTRALYTICS_MODEL_PREPROCESSING_IMPLEMENTATION
    context_schema_version: ClassVar[int] = 2

    def __post_init__(self) -> None:
        _exact_str(
            self.submitted_input_mode,
            ULTRALYTICS_SUBMITTED_INPUT_MODES,
            label="Ultralytics submitted input mode",
        )


@dataclass(frozen=True)
class ExternalProgramStagedFrameStatement:
    """What Palette staged for a separate keypoint program, and nothing more."""

    preprocessing_profile_id: str
    preprocessing_profile_version: int
    preprocessing_input_mode: str
    staged_frame_shape_hw: tuple[int, int]
    result_pixel_convention: str

    implementation: ClassVar[str] = EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION
    context_schema_version: ClassVar[int] = 3

    # Fixed statements of this implementation.  Each is persisted verbatim and
    # each is a fact the resolver required the producer document to state.
    model_input_frame_role: ClassVar[str] = (
        "external_program_staged_frame_persisted_at_model_input_node_v1"
    )
    staged_frame_dtype: ClassVar[str] = "uint8"
    staged_frame_value_range: ClassVar[str] = "closed_0_255"
    staged_pixel_value_mapping: ClassVar[str] = TAILCYCLENET_PIXEL_VALUE_MAPPING
    matches_roi_pixel_contract: ClassVar[bool] = False
    staged_frame_channel_semantics: ClassVar[str] = (
        "mapped_luma_staged_as_lossless_full_range_video_"
        "decoded_by_program_to_rgb24_three_equal_channels_v1"
    )
    box_prompt: ClassVar[str] = TAILCYCLENET_BOX_PROMPT
    program_internal_preprocessing: ClassVar[str] = (
        "program_internal_crop_and_resize_not_controlled_or_described_by_palette_v1"
    )
    result_coordinate_contract: ClassVar[str] = (
        EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT
    )
    direction_used_for_input: ClassVar[str] = "roi_local_px_to_staged_frame_px"
    persisted_transform_direction: ClassVar[str] = "staged_frame_px_to_roi_local_px"

    def __post_init__(self) -> None:
        if (
            self.preprocessing_profile_id != TAILCYCLENET_PREPROCESSING_PROFILE_ID
            or type(self.preprocessing_profile_version) is not int
            or self.preprocessing_profile_version
            != TAILCYCLENET_PREPROCESSING_PROFILE_VERSION
            or self.preprocessing_input_mode != TAILCYCLENET_PREPROCESSING_INPUT_MODE
        ):
            raise ValueError(
                "External-program staged-frame statements are admitted only for "
                f"{TAILCYCLENET_PREPROCESSING_PROFILE_ID!r} version "
                f"{TAILCYCLENET_PREPROCESSING_PROFILE_VERSION} with input mode "
                f"{TAILCYCLENET_PREPROCESSING_INPUT_MODE!r}."
            )
        shape = self.staged_frame_shape_hw
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or any(type(item) is not int or item <= 0 for item in shape)
        ):
            raise ValueError(
                "External-program staged frame shape must be two positive exact integers."
            )
        _exact_str(
            self.result_pixel_convention,
            EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTIONS,
            label="External-program result pixel convention",
        )

    def statement_fields(self) -> dict[str, Any]:
        """Return the persisted statement fields (frame mechanics excluded)."""

        return {
            "implementation": self.implementation,
            "preprocessing_profile_id": self.preprocessing_profile_id,
            "preprocessing_profile_version": self.preprocessing_profile_version,
            "preprocessing_input_mode": self.preprocessing_input_mode,
            "model_input_frame_role": self.model_input_frame_role,
            "staged_frame_dtype": self.staged_frame_dtype,
            "staged_frame_value_range": self.staged_frame_value_range,
            "staged_frame_shape_hw": [int(item) for item in self.staged_frame_shape_hw],
            "staged_pixel_value_mapping": self.staged_pixel_value_mapping,
            "matches_roi_pixel_contract": self.matches_roi_pixel_contract,
            "staged_frame_channel_semantics": self.staged_frame_channel_semantics,
            "box_prompt": self.box_prompt,
            "program_internal_preprocessing": self.program_internal_preprocessing,
            "result_coordinate_contract": self.result_coordinate_contract,
            "result_pixel_convention": self.result_pixel_convention,
            "direction_used_for_input": self.direction_used_for_input,
            "persisted_transform_direction": self.persisted_transform_direction,
        }

    @classmethod
    def from_statement_fields(
        cls, value: Mapping[str, Any]
    ) -> "ExternalProgramStagedFrameStatement":
        """Parse persisted statement fields and require their exact canonical form."""

        if not isinstance(value, Mapping):
            raise ValueError("External-program statement must be an object.")
        shape = value.get("staged_frame_shape_hw")
        if type(shape) is not list or len(shape) != 2:
            raise ValueError("External-program staged_frame_shape_hw must be [H, W].")
        statement = cls(
            preprocessing_profile_id=value.get("preprocessing_profile_id"),
            preprocessing_profile_version=value.get("preprocessing_profile_version"),
            preprocessing_input_mode=value.get("preprocessing_input_mode"),
            staged_frame_shape_hw=tuple(shape),
            result_pixel_convention=value.get("result_pixel_convention"),
        )
        expected = statement.statement_fields()
        for name, wanted in expected.items():
            observed = value.get(name, _MISSING)
            if type(observed) is not type(wanted) or observed != wanted:
                raise ValueError(
                    f"External-program statement field {name!r} differs from its "
                    "exact canonical value."
                )
        return statement


KeypointModelPreprocessingStatement = Union[
    UltralyticsSubmittedInputStatement,
    ExternalProgramStagedFrameStatement,
]


def require_keypoint_model_preprocessing_statement(
    value: Any,
) -> KeypointModelPreprocessingStatement:
    if type(value) not in {
        UltralyticsSubmittedInputStatement,
        ExternalProgramStagedFrameStatement,
    }:
        raise ValueError("An exact keypoint model-preprocessing statement is required.")
    return value


def _resolve_tailcyclenet(
    preprocessing: Any, document: Mapping[str, Any]
) -> tuple[ModelInputTransform, ExternalProgramStagedFrameStatement]:
    if (
        type(preprocessing.profile_version) is not int
        or preprocessing.profile_version != TAILCYCLENET_PREPROCESSING_PROFILE_VERSION
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing profile version is unsupported."
        )
    mixed = sorted(_ULTRALYTICS_RUNTIME_DOCUMENT_KEYS.intersection(document))
    if mixed:
        raise ValueError(
            "TailCycleNet keypoint preprocessing carries Ultralytics runtime "
            f"fields {mixed!r}."
        )
    if (
        preprocessing.input_mode != TAILCYCLENET_PREPROCESSING_INPUT_MODE
        or document.get("coordinate_contract_mode") != "legacy_noncanonical"
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing input mode or coordinate contract "
            "mode is inconsistent."
        )
    pixels = document.get("model_input_pixels")
    if (
        not isinstance(pixels, Mapping)
        or pixels.get("mapping") != TAILCYCLENET_PIXEL_VALUE_MAPPING
        or pixels.get("formula") != TAILCYCLENET_PIXEL_VALUE_MAPPING_FORMULA
        or pixels.get("applied_by") != TAILCYCLENET_PIXEL_VALUE_MAPPING_APPLIED_BY
        or pixels.get("matches_roi_pixel_contract") is not False
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing must declare the exact "
            f"{TAILCYCLENET_PIXEL_VALUE_MAPPING!r} pixel mapping applied by Palette "
            "and matches_roi_pixel_contract false."
        )
    if document.get("program_decoded_channels") != TAILCYCLENET_PROGRAM_DECODED_CHANNELS:
        raise ValueError(
            "TailCycleNet keypoint preprocessing must state program_decoded_channels "
            f"{TAILCYCLENET_PROGRAM_DECODED_CHANNELS!r}."
        )
    if document.get("box_prompt") != TAILCYCLENET_BOX_PROMPT:
        raise ValueError(
            "TailCycleNet keypoint preprocessing must state a whole-crop box prompt."
        )
    if (
        document.get("result_coordinate_contract")
        != EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing lacks the exact result-coordinate "
            "statement."
        )
    result_pixel_convention = document.get("result_pixel_convention")
    if (
        type(result_pixel_convention) is not str
        or result_pixel_convention not in EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTIONS
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing must state an admitted "
            "result_pixel_convention "
            f"{sorted(EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTIONS)!r}; got "
            f"{result_pixel_convention!r}."
        )
    source_dtype = document.get("source_pixel_dtype")
    source_shape = document.get("source_pixel_shape")
    if (
        source_dtype != TAILCYCLENET_SOURCE_PIXEL_DTYPE
        or type(source_shape) is not list
        or len(source_shape) != 3
        or any(type(item) is not int or item <= 0 for item in source_shape)
    ):
        raise ValueError(
            "TailCycleNet keypoint preprocessing requires a uint8 [N, H, W] "
            "source pixel cache."
        )
    transform_value = document.get(EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY)
    if not isinstance(transform_value, Mapping):
        raise ValueError(
            "TailCycleNet keypoint preprocessing lacks "
            f"{EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY}."
        )
    transform = model_input_transform_from_attrs(dict(transform_value))
    if dict(transform_value) != transform.to_attrs():
        raise ValueError(
            f"TailCycleNet {EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY} is not in "
            "its exact canonical form."
        )
    staged_shape = (int(source_shape[1]), int(source_shape[2]))
    if (
        transform.name != "identity"
        or not transform.is_identity
        or transform.native_shape != staged_shape
        or transform.model_shape != staged_shape
    ):
        raise ValueError(
            "TailCycleNet staged frames must be the native ROI grid: the "
            "staged-frame-to-ROI transform must be the identity on the source "
            "pixel shape."
        )
    statement = ExternalProgramStagedFrameStatement(
        preprocessing_profile_id=preprocessing.profile_id,
        preprocessing_profile_version=preprocessing.profile_version,
        preprocessing_input_mode=preprocessing.input_mode,
        staged_frame_shape_hw=staged_shape,
        result_pixel_convention=result_pixel_convention,
    )
    return transform, statement


def resolve_keypoint_model_preprocessing(
    preprocessing: Any,
) -> tuple[ModelInputTransform, KeypointModelPreprocessingStatement]:
    """Return the exact frame transform and the model-preprocessing statement.

    The ordinary keypoint profile records the Ultralytics runtime directly in
    its preprocessing document.  Direct-hybrid finalization records the same
    runtime evidence under ``observed_runtime`` because its outer input mode
    describes the row-signature-bound hybrid pixel provider.  The TailCycleNet
    profile records frames staged for a separate program.  Every supported
    profile is validated at its own full strength before a runtime is returned.
    """

    document = preprocessing.document
    if not isinstance(document, Mapping):
        raise ValueError("Keypoint preprocessing document must be an object.")

    if preprocessing.profile_id == TAILCYCLENET_PREPROCESSING_PROFILE_ID:
        return _resolve_tailcyclenet(preprocessing, document)

    external = sorted(_EXTERNAL_PROGRAM_DOCUMENT_KEYS.intersection(document))
    if external:
        raise ValueError(
            "Ultralytics keypoint preprocessing carries external-program fields "
            f"{external!r}."
        )

    runtime: Mapping[str, Any] | None = None
    if preprocessing.profile_id == DIRECT_HYBRID_TERMINAL_EVIDENCE_PROFILE:
        if preprocessing.profile_version != 1:
            raise ValueError(
                "Direct-hybrid keypoint preprocessing profile version is unsupported."
            )
        runtime_value = document.get("observed_runtime")
        if (
            not isinstance(runtime_value, Mapping)
            or document.get("evidence_semantics")
            != "observed_completed_inference_runtime_v1"
            or document.get("coordinate_contract_mode") != "legacy_noncanonical"
            or preprocessing.input_mode != "numpy_list"
            or document.get("observed_input_mode_effective") != "numpy-list"
            or runtime_value.get("input_mode_effective") != "numpy-list"
        ):
            raise ValueError(
                "Direct-hybrid keypoint preprocessing runtime evidence is inconsistent."
            )
        runtime = runtime_value
        transform_value = runtime.get("model_input_transform")
        submitted_input_mode = "numpy-list"
    else:
        transform_value = document.get("model_input_transform")
        submitted_input_mode = document.get("model_input_mode")
        if submitted_input_mode is None and preprocessing.input_mode in {
            "numpy-list",
            "tensor",
        }:
            submitted_input_mode = preprocessing.input_mode

    if not isinstance(transform_value, Mapping):
        raise ValueError("Keypoint preprocessing lacks model_input_transform.")
    if submitted_input_mode not in ULTRALYTICS_SUBMITTED_INPUT_MODES:
        raise ValueError(
            "Keypoint preprocessing lacks an exact submitted model input mode."
        )
    transform = model_input_transform_from_attrs(dict(transform_value))

    if runtime is not None:
        expected_shapes = {
            "model_input_shape_hw": list(transform.model_shape),
            "model_network_input_shape_hw": list(transform.model_shape),
            "native_roi_shape_hw": list(transform.native_shape),
        }
        if any(
            runtime.get(name) != expected for name, expected in expected_shapes.items()
        ):
            raise ValueError(
                "Direct-hybrid runtime extents differ from model_input_transform."
            )

    return transform, UltralyticsSubmittedInputStatement(str(submitted_input_mode))


def resolve_keypoint_preprocessing_runtime(
    preprocessing: Any,
) -> tuple[ModelInputTransform, str]:
    """Return the exact model transform and Ultralytics submitted input mode.

    Retained for callers that need the Ultralytics submitted mode.  An
    external-program profile has no submitted input mode and is refused here;
    use :func:`resolve_keypoint_model_preprocessing` for it.
    """

    transform, statement = resolve_keypoint_model_preprocessing(preprocessing)
    if type(statement) is not UltralyticsSubmittedInputStatement:
        raise ValueError(
            "External-program keypoint preprocessing has no submitted model input "
            "mode; resolve it with resolve_keypoint_model_preprocessing."
        )
    return transform, statement.submitted_input_mode


__all__ = [
    "EXTERNAL_PROGRAM_MODEL_PREPROCESSING_IMPLEMENTATION",
    "EXTERNAL_PROGRAM_RESULT_COORDINATE_CONTRACT",
    "EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTION_INHERITED",
    "EXTERNAL_PROGRAM_RESULT_PIXEL_CONVENTIONS",
    "EXTERNAL_PROGRAM_STAGED_FRAME_TRANSFORM_KEY",
    "ExternalProgramStagedFrameStatement",
    "KeypointModelPreprocessingStatement",
    "TAILCYCLENET_PREPROCESSING_INPUT_MODE",
    "TAILCYCLENET_PREPROCESSING_PROFILE_ID",
    "TAILCYCLENET_PREPROCESSING_PROFILE_VERSION",
    "ULTRALYTICS_MODEL_PREPROCESSING_IMPLEMENTATION",
    "UltralyticsSubmittedInputStatement",
    "require_keypoint_model_preprocessing_statement",
    "resolve_keypoint_model_preprocessing",
    "resolve_keypoint_preprocessing_runtime",
]
