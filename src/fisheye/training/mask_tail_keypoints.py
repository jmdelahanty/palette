"""Named training-label recipe using the maintained subject-shape geometry."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fisheye.analysis.subject_shape_runs import (
    BodyFrameBatch,
    CENTERLINE_SAMPLE_COUNT,
    HEAD_ANCHORED_CENTERLINE_METHOD,
    HEAD_ANCHORED_HEAD_SCORE_MARGIN_PX,
    HEAD_ANCHORED_SNOUT_SCORE_WEIGHT,
    HEAD_ANCHORED_TAIL_GEODESIC_MARGIN_PX,
    HEAD_ANCHORED_JOIN_MAX_ARCLENGTH_PX,
    HEAD_ANCHORED_JOIN_ARCLENGTH_SCORE_WEIGHT,
    CENTERLINE_SNOUT_EXTENSION_MAX_DISTANCE_PX,
    CENTERLINE_SNOUT_EXTENSION_MAX_LENGTH_RATIO,
    CENTERLINE_SNOUT_EXTENSION_MAX_EXTRA_PX,
    SNOUT_TIP_METHOD,
    _compute_caudal_anchor_batch,
    _compute_centerline_batch,
    _compute_snout_tip_batch,
    _decode_reason_rows,
)
from fisheye.analysis.subject_shape_spline import (
    _resample_polyline,
    fit_subject_body_spline_batch,
    sample_spline_segment_by_arclength,
)
from fisheye.shared.subject_shape_coordinate_publication import (
    derive_canonical_subject_shape_body_frame,
)
from fisheye.shared.detect_reason_codec import encode_reason_bytes
from fisheye.shared.mask_geometry import mask_pixel_centroid
from fisheye.shared.reviewed_mask_rows import MASK_CENTROID_POINT_RULE
from fisheye.shared.keypoint_origin import (
    MANUAL,
    MASK_DERIVED,
    MISSING,
    RECOVERED_HEAD,
    keypoint_origin_codebook,
)

LEGACY_SCHEMA_NAME = "head_tail11_fins_v1"
SCHEMA_NAME = "head_tail11_fins_v2"
# The 15-point layout (2026-12-24): the 19 points of ``SCHEMA_NAME`` without
# the four pectoral fin points (indices 14-17), in the same order, so
# ``snout_tip`` is index 14. It is a separate skeleton with its own recipe id
# and run names; a 19-point run is never converted to it. Only an explicit
# request (``pose_schema``) selects it.
NO_FINS_SCHEMA_NAME = "head_tail11_v1"
# Per pose schema: (point count, snout index or None, run-name stem). In
# every layout the head points are indices 0-2 and the tail stations 3-13.
_POINT_LAYOUTS = {
    LEGACY_SCHEMA_NAME: (18, None, "head_tail11_fins"),
    SCHEMA_NAME: (19, 18, "head_tail11_fins"),
    NO_FINS_SCHEMA_NAME: (15, 14, "head_tail11"),
}


def checked_pose_schema(schema_name):
    """``schema_name`` if it is a registered mask-tail layout; refuse anything else."""
    if schema_name not in _POINT_LAYOUTS:
        raise ValueError(f"Unsupported recovered pose schema: {schema_name}")
    return schema_name


def layout_point_count(schema_name) -> int:
    return _POINT_LAYOUTS[checked_pose_schema(schema_name)][0]


def layout_snout_index(schema_name):
    """Index of ``snout_tip`` in the layout; ``None`` when it has no snout point."""
    return _POINT_LAYOUTS[checked_pose_schema(schema_name)][1]


def layout_run_name_stem(schema_name) -> str:
    """Stem of the layout's keypoint run names: ``<stem>_seed_<version>``, ``<stem>_edit_<version>``."""
    return _POINT_LAYOUTS[checked_pose_schema(schema_name)][2]


RUN_NAME_STEMS = tuple(sorted({layout[2] for layout in _POINT_LAYOUTS.values()}))

# Rules for a saved training row of a layout whose points can be marked not
# visible (the maintainer, 2026-12-24). Only the 15-point layout can, so only
# it has an entry. ``required_placed``: points that must be placed for the row
# to be usable; any other point may be marked. ``swim_bladder`` is the centre
# of the swim-bladder mask; ``tail_base`` is the start of the tail, at the
# caudal end of the swim bladder on the body's centreline. Together they fix
# where the fish is and which way its tail leaves the body.
# ``marked_row_box_floor``: a row with a marked point is usable only if the
# box of its placed points meets the merged export's floor
# (``MIN_MARKED_ROW_BOX_SIDE_PX``). These rows leave through the listing
# tool, not the merged export, so the floor is applied when the row is saved.
_MARKED_ROW_RULES = {
    NO_FINS_SCHEMA_NAME: {
        "required_placed": ("swim_bladder", "tail_base"),
        "marked_row_box_floor": True,
    },
}


def declared_layout(run_attrs):
    """The mask-tail layout a keypoint run declares (its ``pose_schema`` name); ``None`` for any other run."""
    schema = run_attrs.get("pose_schema") if run_attrs is not None else None
    name = schema.get("name") if isinstance(schema, Mapping) else None
    return name if name in _POINT_LAYOUTS else None


def layout_required_placed_points(schema_name) -> tuple[str, ...]:
    """Labels a usable training row of the layout must have placed; empty when it has no such rule."""
    return tuple(_MARKED_ROW_RULES.get(schema_name, {}).get("required_placed", ()))


def layout_holds_marked_rows_to_box_floor(schema_name) -> bool:
    """Whether a saved row of the layout with a marked point must meet the box floor."""
    return bool(_MARKED_ROW_RULES.get(schema_name, {}).get("marked_row_box_floor", False))


LEGACY_RECIPE = {
    "id": "recovered_head_oriented_subject_shape_tail11_arclength_v1",
    "orientation": "existing_head3_camera_y_down_axes_in_roi",
    "centerline": "subject_shape_snout_extended_longest_skeleton_endpoint_path",
    "tail_base": "caudal_swim_contour_projection_centerline_arclength_fraction",
    "spline_degree": 3,
    "spline_smoothing": 0.0,
    "centerline_sample_count": CENTERLINE_SAMPLE_COUNT,
    "sampling": "integrated_spline_speed_inverse_interpolation",
    "integration_samples": 4097,
    "tail_sample_s": np.linspace(0, 1, 11).tolist(),
    "mask_cleanup": "none",
    "outside_body_policy": "fail_row",
}
RECIPE = {
    **LEGACY_RECIPE,
    "id": "recovered_head_oriented_subject_shape_snout_tail11_arclength_v2",
    "snout_tip_estimator": SNOUT_TIP_METHOD,
    "snout_projection_tolerance_px": 1.0,
}
ORIGIN_CODES = keypoint_origin_codebook(MISSING, RECOVERED_HEAD, MASK_DERIVED, MANUAL)
VISIBLE_ENDPOINT_RECIPE_ID = "recovered_head_oriented_subject_shape_visible_endpoint_tail11_v3"
HEAD_ANCHORED_RECIPE_ID = "recovered_head_anchored_subject_shape_tail11_v4"
HEAD_ANCHORED_RECIPE = {
    **RECIPE,
    "id": HEAD_ANCHORED_RECIPE_ID,
    "centerline": HEAD_ANCHORED_CENTERLINE_METHOD,
    "head_score_margin_px": HEAD_ANCHORED_HEAD_SCORE_MARGIN_PX,
    "head_score_snout_distance_weight": HEAD_ANCHORED_SNOUT_SCORE_WEIGHT,
    "tail_geodesic_margin_px": HEAD_ANCHORED_TAIL_GEODESIC_MARGIN_PX,
    "head_join_max_arclength_px": HEAD_ANCHORED_JOIN_MAX_ARCLENGTH_PX,
    "head_join_arclength_score_weight": HEAD_ANCHORED_JOIN_ARCLENGTH_SCORE_WEIGHT,
    "snout_bridge_max_distance_px": CENTERLINE_SNOUT_EXTENSION_MAX_DISTANCE_PX,
    "snout_bridge_max_length_ratio": CENTERLINE_SNOUT_EXTENSION_MAX_LENGTH_RATIO,
    "snout_bridge_max_extra_px": CENTERLINE_SNOUT_EXTENSION_MAX_EXTRA_PX,
}


# Head points taken from approved masks instead of a keypoint run. The tail
# geometry (recipe ``id``) is unchanged; only the orientation's input differs,
# so a mask-sourced recipe names this orientation and the head-point method.
HEAD_POINT_LABELS = ("swim_bladder", "eye_left", "eye_right")
MASK_CENTROID_HEAD_ORIENTATION = (
    "approved_mask_head3_pixel_centroids_camera_y_down_axes_in_roi"
)
# The id is defined in fisheye.shared.reviewed_mask_rows (imported above), so
# that code below the training layer can check a record against it.
MASK_HEAD_POINT_METHOD = MASK_CENTROID_POINT_RULE
# ``mask_pixel_centroid`` reports raster indices (pixel_center: pixel i is
# centred at i). Stored ``keypoints_roi`` are ``continuous`` ROI points
# (shared/coordinate_surface_contract.py ROI_POINT_PIXEL_CONVENTION), which the
# coordinate-spaces contract defines as pixel-edge continuous: pixel i is
# centred at i + 0.5 (docs/design/2026-10-12-coordinate-spaces-contract).
PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX = 0.5


# Partial supervision (2026-12-23). A row's mask component can be unsupervised
# (``target_valid_channels`` false: a seed row nobody drew). Its pixels, even
# stray ones, are never read for a point, and the points that need it start
# missing with this reason, as failed tails do.
UNSUPERVISED_COMPONENT_REASON = "mask_component_unsupervised"


def supervised_mask_pixels(masks, target_valid):
    """``masks`` with every unsupervised row/channel zeroed; the input when all are supervised."""
    valid = np.asarray(target_valid, dtype=bool)
    if valid.all():
        return masks
    cleared = np.array(masks, copy=True)
    cleared[~valid] = 0
    return cleared


def unsupervised_derivation_blocks(unsupervised_components, *, head_source):
    """Which derivations an unsupervised set blocks: (head labels, tail, snout).

    ``head_source`` ``"masks"``: a head point needs its own component; the
    body frame needs all three, so the tail (also ``subject_body`` and
    ``swim_bladder``) and the snout (also ``subject_body``) need them too.
    Otherwise head points come from keypoints: the tail needs ``subject_body``
    and ``swim_bladder``, the snout ``subject_body``; eye masks are not read.
    """
    missing = set(unsupervised_components)
    body = "subject_body" in missing
    if head_source == "masks":
        heads = {label for label in HEAD_POINT_LABELS if label in missing}
        frame = bool(heads)
        return heads, frame or body or "swim_bladder" in missing, frame or body
    return set(), body or "swim_bladder" in missing, body


# A version derived from another version's editable mask run (a mask-Apply
# successor, or --refined-mask-run) counts a row and component as supervised
# where that version's snapshot did, or where a person applied an edit to it
# in the editable run (``edit_applied``: the pixels differ from the snapshot).
SUPERVISION_FROM_EDITS_RULE = (
    "supervised_where_snapshot_target_valid_or_editable_run_edit_applied_v1"
)


def supervision_after_edits(
    snapshot_valid, edit_applied, masks, labels, *, binding, row_identity,
    snapshot_run, editable_run,
):
    """Effective ``target_valid_channels``, and the record of what edits supervised.

    The record lists every row and component that the version's original
    source left unsupervised (``partial_supervision`` in ``binding``, or the
    snapshot's own false entries) and that is supervised now, saying whether
    this step's ``edit_applied`` or an earlier version's snapshot made it so
    and whether the channel has pixels (an erase-only edit supervises an
    empty part: nothing is derived from it). ``None`` when there is nothing to
    record.
    """
    snapshot_valid = np.asarray(snapshot_valid, dtype=bool)
    edit_applied = np.asarray(edit_applied, dtype=bool)
    if edit_applied.shape != snapshot_valid.shape:
        raise ValueError("Editable run edit_applied does not match the snapshot's supervision")
    valid = snapshot_valid | edit_applied
    partial = binding.get("partial_supervision") if isinstance(binding, dict) else None
    if isinstance(partial, dict):
        baseline = sorted(
            (int(row["mask_row"]), list(labels).index(component))
            for row in partial.get("rows") or []
            for component in row["unsupervised_components"]
        )
    else:
        baseline = [tuple(int(v) for v in pair) for pair in np.argwhere(~snapshot_valid)]
    rows = [
        {
            "mask_row": row,
            **row_identity(row),
            "component": str(labels[column]),
            "by": (
                "edit_applied_in_editable_run"
                if edit_applied[row, column] and not snapshot_valid[row, column]
                else "earlier_version_snapshot"
            ),
            "pixels_present": bool(np.asarray(masks[row, column]).any()),
        }
        for row, column in baseline
        if valid[row, column]
    ]
    if not rows:
        return valid, None
    return valid, {
        "rule": SUPERVISION_FROM_EDITS_RULE,
        "snapshot_run": snapshot_run,
        "editable_run": editable_run,
        "rows": rows,
    }


def unsupervised_reason(unsupervised_components):
    return UNSUPERVISED_COMPONENT_REASON + ":" + "+".join(unsupervised_components)


def mask_centroid_head_points(
    masks, mask_labels, *, point_labels=HEAD_POINT_LABELS
) -> np.ndarray:
    """Head points (N, 3, 2) from each row's swim_bladder/eye_left/eye_right masks.

    Each point is ``fisheye.shared.mask_geometry.mask_pixel_centroid`` of that
    row's channel, the unweighted mean of its foreground pixel indices
    (pixel_center convention), plus 0.5 px in x and y. The result is in the
    stored keypoint convention: continuous ROI pixels whose origin is the
    top-left corner of pixel (0, 0), so pixel (i, j) is centred at
    (i + 0.5, j + 0.5). An empty channel yields NaN for that point: nothing
    is invented. Left and right are the mask run's own channel names.

    The historical recipes store ``derive_tail_seed``'s tail stations and
    snout tip in raster-index coordinates; the ``continuous_pixel_edge``
    recipes store them in this same convention (see ``CONTINUOUS_RECIPE_IDS``).

    ``point_labels`` names the channels to take points from, in output order
    (default: the three head points). A caller that needs one of them, by the
    same rule, names only that channel and gets ``(N, len(point_labels), 2)``.
    """
    masks = np.asarray(masks)
    labels = tuple(mask_labels)
    wanted = tuple(point_labels)
    if masks.ndim != 4 or masks.dtype != np.uint8 or len(labels) != masks.shape[1]:
        raise ValueError("Expected uint8 (N,C,H,W) masks with one label per channel")
    missing = [name for name in wanted if name not in labels]
    if missing:
        raise ValueError(
            "Mask-derived head points need the mask channels "
            + ", ".join(wanted)
            + "; missing: "
            + ", ".join(missing)
        )
    channels = [labels.index(name) for name in wanted]
    points = np.full((len(masks), len(wanted), 2), np.nan, np.float32)
    for row in range(len(masks)):
        for point, channel in enumerate(channels):
            points[row, point] = mask_pixel_centroid(masks[row, channel])
    return points + np.float32(PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX)


# Pixel convention of a recipe's mask-derived points (2026-12-23).
#
# Stored ``keypoints_roi`` are ``continuous`` ROI points: pixel i is centred at
# i + 0.5 (coordinate-spaces contract, section 2). The subject-shape geometry
# works on rasters, where pixel i is centred at i. Recipes without
# ``stored_point_convention`` (every id above) feed head points into that
# geometry unshifted and store its outputs unshifted: their mask-derived
# points are raster-index coordinates, 0.5 px up and left of the stored
# convention. They keep that exact meaning and output.
#
# The ``continuous_pixel_edge`` recipes convert at the boundary, both ways:
# head points (stored convention) enter the geometry minus 0.5 px, and every
# mask-derived coordinate the payload stores (tail stations, snout tip,
# ``tail_base_polyline_xy``, ``swim_caudal_anchor_xy``) leaves it plus 0.5 px.
# Head points are stored unchanged. Pixel tests (the inside-body ``np.rint``
# lookup, the snout inside-crop test) run on the raster values, so they test
# exactly the pixels they test under the old recipes. Lengths and spline
# parameters do not depend on the convention.
RASTER_INDEX_POINTS = "raster_index"
CONTINUOUS_PIXEL_EDGE_POINTS = "continuous_pixel_edge"
POINT_CONVENTIONS = (RASTER_INDEX_POINTS, CONTINUOUS_PIXEL_EDGE_POINTS)
POINT_CONVENTION_KEY = "stored_point_convention"
CONTINUOUS_RECIPE_IDS = {
    LEGACY_RECIPE["id"]: "recovered_head_oriented_subject_shape_tail11_arclength_continuous_px_v1",
    RECIPE["id"]: "recovered_head_oriented_subject_shape_snout_tail11_arclength_continuous_px_v2",
    VISIBLE_ENDPOINT_RECIPE_ID: "recovered_head_oriented_subject_shape_visible_endpoint_tail11_continuous_px_v3",
    HEAD_ANCHORED_RECIPE_ID: "recovered_head_anchored_subject_shape_tail11_continuous_px_v4",
}
# The 15-point layout's recipe: the fields of the 19-point continuous recipe
# (same geometry for the points it keeps) under its own id. It exists in the
# continuous pixel-edge convention only, and registers no visible-endpoint or
# head-anchored variant (those belong to mask-Apply tail successors, which
# this layout does not have).
NO_FINS_RECIPE_ID = (
    "recovered_head_oriented_subject_shape_snout_tail11_no_fins_arclength_continuous_px_v1"
)
CONTINUOUS_KEYPOINT_HEAD_ORIENTATION = (
    "existing_head3_minus_half_pixel_raster_camera_y_down_axes_in_roi"
)
CONTINUOUS_MASK_CENTROID_HEAD_ORIENTATION = (
    "approved_mask_head3_pixel_centroids_minus_half_pixel_raster_camera_y_down_axes_in_roi"
)
_CONTINUOUS_RECIPE_FIELDS = {
    POINT_CONVENTION_KEY: CONTINUOUS_PIXEL_EDGE_POINTS,
    "geometry_input": "stored_head_points_minus_0.5px_to_raster_index",
    "geometry_output": "mask_derived_points_plus_0.5px_to_continuous_pixel_edge",
}


def checked_point_convention(value):
    if value not in POINT_CONVENTIONS:
        raise ValueError(
            f"Unknown mask-derived point convention {value!r}; expected one of "
            + ", ".join(POINT_CONVENTIONS)
        )
    return value


def recipe_point_convention(recipe) -> str:
    """Convention a recorded recipe declares; raster index when it declares none."""
    if not isinstance(recipe, dict) or POINT_CONVENTION_KEY not in recipe:
        return RASTER_INDEX_POINTS
    return checked_point_convention(recipe[POINT_CONVENTION_KEY])


def _in_convention(recipe, point_convention):
    if checked_point_convention(point_convention) == RASTER_INDEX_POINTS:
        return recipe
    return {
        **recipe,
        "id": CONTINUOUS_RECIPE_IDS[recipe["id"]],
        "orientation": CONTINUOUS_KEYPOINT_HEAD_ORIENTATION,
        **_CONTINUOUS_RECIPE_FIELDS,
    }


def mask_head_orientation(point_convention=RASTER_INDEX_POINTS) -> str:
    """Orientation id of a recipe whose head points are approved-mask centroids."""
    if checked_point_convention(point_convention) == RASTER_INDEX_POINTS:
        return MASK_CENTROID_HEAD_ORIENTATION
    return CONTINUOUS_MASK_CENTROID_HEAD_ORIENTATION


def recipe_with_visible_endpoint(schema_name, *, point_convention=RASTER_INDEX_POINTS):
    if schema_name == NO_FINS_SCHEMA_NAME:
        raise ValueError(
            f"No visible-endpoint recipe is registered for {NO_FINS_SCHEMA_NAME}"
        )
    return _in_convention(
        {
            **recipe_for_schema(schema_name),
            "id": VISIBLE_ENDPOINT_RECIPE_ID,
            "crop_border_policy": "accepted_roi_visible_centerline_endpoint_no_extrapolation_v1",
        },
        point_convention,
    )


def registered_recipe(
    schema_name: str,
    *,
    method: str = "legacy",
    visible_endpoint: bool = False,
    point_convention: str = RASTER_INDEX_POINTS,
):
    if method == "legacy":
        return (
            recipe_with_visible_endpoint(schema_name, point_convention=point_convention)
            if visible_endpoint
            else recipe_for_schema(schema_name, point_convention=point_convention)
        )
    if method != HEAD_ANCHORED_CENTERLINE_METHOD or schema_name != SCHEMA_NAME:
        raise ValueError("Unsupported training centerline method or pose schema")
    recipe = dict(HEAD_ANCHORED_RECIPE)
    if visible_endpoint:
        recipe["crop_border_policy"] = "accepted_roi_visible_centerline_endpoint_no_extrapolation_v1"
    return _in_convention(recipe, point_convention)


def recipe_for_schema(schema_name, *, point_convention=RASTER_INDEX_POINTS):
    if schema_name == LEGACY_SCHEMA_NAME:
        return _in_convention(LEGACY_RECIPE, point_convention)
    if schema_name == SCHEMA_NAME:
        return _in_convention(RECIPE, point_convention)
    if schema_name == NO_FINS_SCHEMA_NAME:
        if checked_point_convention(point_convention) != CONTINUOUS_PIXEL_EDGE_POINTS:
            raise ValueError(
                f"{NO_FINS_SCHEMA_NAME} has only {CONTINUOUS_PIXEL_EDGE_POINTS} "
                f"recipes; it has no {point_convention} variant"
            )
        return {
            **_in_convention(RECIPE, CONTINUOUS_PIXEL_EDGE_POINTS),
            "id": NO_FINS_RECIPE_ID,
        }
    raise ValueError(f"Unsupported recovered pose schema: {schema_name}")


def derive_tail_seed(
    masks: np.ndarray,
    mask_labels: tuple[str, ...],
    head_points: np.ndarray,
    *,
    schema_name: str = SCHEMA_NAME,
    accepted_crop_border_rows: np.ndarray | None = None,
    method: str = "legacy",
    point_convention: str = RASTER_INDEX_POINTS,
) -> dict[str, np.ndarray]:
    """Keep every row, preserve head coordinates, leave fins/failures as NaNs.

    The layout (point count, snout index) follows ``schema_name``; the
    15-point layout has no fin points.

    ``point_convention`` is the recipe's (see ``CONTINUOUS_RECIPE_IDS``). The
    default, ``raster_index``, is the historical behaviour, byte for byte.
    """
    recipe = registered_recipe(
        schema_name, method=method, point_convention=point_convention
    )
    # Raster-to-stored offset: 0 for the historical recipes.
    offset = (
        PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX
        if point_convention == CONTINUOUS_PIXEL_EDGE_POINTS
        else 0.0
    )
    snout_index = layout_snout_index(schema_name)
    include_snout = snout_index is not None
    masks, head = np.asarray(masks), np.asarray(head_points)
    if (
        masks.ndim != 4
        or masks.dtype != np.uint8
        or head.shape != (len(masks), 3, 2)
        or head.dtype.kind != "f"
        or len(mask_labels) != masks.shape[1]
        or len(set(mask_labels)) != len(mask_labels)
    ):
        raise ValueError("Expected uint8 (N,C,H,W) masks and float (N,3,2) head points")
    if not {"subject_body", "swim_bladder"}.issubset(mask_labels):
        raise ValueError("Body and swim-bladder mask channels are required")
    body, swim = (
        masks[:, mask_labels.index(name)] for name in ("subject_body", "swim_bladder")
    )
    geometry_head = head - head.dtype.type(offset) if offset else head
    frame = BodyFrameBatch(
        **derive_canonical_subject_shape_body_frame(
            ("swim_bladder", "eye_left", "eye_right"),
            geometry_head,
            np.isfinite(geometry_head).all(axis=2),
        )
    )
    snout = _compute_snout_tip_batch(
        body,
        frame,
        source_body_qc=None,
        projection_tolerance_px=recipe.get("snout_projection_tolerance_px", 1.0),
    )
    anchor = _compute_caudal_anchor_batch(swim, frame)
    center = _compute_centerline_batch(
        body, frame, anchor, snout_tip=snout, crop_to_foreground=True,
        method=method,
    )
    spline = fit_subject_body_spline_batch(
        center.centerline_xy,
        center.centerline_valid,
        center.tail_base_valid,
        center.tail_base_arclength_px,
        centerline_failure_reasons=_decode_reason_rows(
            center.centerline_failure_reason_bytes
        ),
        tail_base_failure_reasons=_decode_reason_rows(
            center.tail_base_failure_reason_bytes
        ),
        centerline_sample_count=CENTERLINE_SAMPLE_COUNT,
        tail_sample_count=11,
    )
    n, _, h, w = masks.shape
    accepted = None
    if accepted_crop_border_rows is not None:
        accepted = np.asarray(accepted_crop_border_rows)
        if accepted.shape != (n,) or accepted.dtype != np.bool_:
            raise ValueError("Expected one boolean crop-border acceptance per ROI")
    point_count = layout_point_count(schema_name)
    points = np.full((n, point_count, 2), np.nan, dtype=head.dtype)
    points[:, :3] = head
    origins = np.zeros((n, point_count), dtype=np.uint8)
    origins[:, :3] = np.where(np.isfinite(head).all(axis=2), 1, 0)
    valid = np.zeros(n, dtype=bool)
    reasons = np.asarray(spline.tail_sample_failure_reasons, dtype=object).copy()
    length = np.full(n, np.nan, dtype=np.float64)
    parameters = np.full((n, 11), np.nan, dtype=np.float64)
    for row in range(n):
        if not spline.tail_sample_valid[row]:
            continue
        touches_border = bool(
            np.any(body[row, (0, -1), :]) or np.any(body[row, :, (0, -1)])
        )
        if touches_border and not (accepted is not None and accepted[row]):
            reasons[row] = "body_touches_crop_border"
            continue
        _, total = _resample_polyline(
            center.centerline_xy[row], CENTERLINE_SAMPLE_COUNT
        )
        start = float(center.tail_base_arclength_px[row]) / total
        degree = int(spline.bspline_degree_used[row])
        knots = spline.bspline_knots[row]
        knots = knots[np.isfinite(knots)]
        control = spline.bspline_control_points_xy[row, : len(knots) - degree - 1]
        try:
            xy, u, arc = sample_spline_segment_by_arclength(
                (knots, control.T, degree),
                start_u=start,
                integration_samples=recipe["integration_samples"],
            )
        except ValueError as exc:
            reasons[row] = f"tail_sampling_failed:{exc}"
            continue
        pixel = np.rint(xy).astype(int)
        if (
            np.any(pixel < 0)
            or np.any(pixel[:, 0] >= w)
            or np.any(pixel[:, 1] >= h)
            or not np.all(body[row, pixel[:, 1], pixel[:, 0]] > 0)
        ):
            reasons[row] = "tail_station_outside_body"
            continue
        points[row, 3:14] = xy
        if offset:
            points[row, 3:14] += points.dtype.type(offset)
        origins[row, 3:14] = ORIGIN_CODES["mask_derived"]
        valid[row], reasons[row], length[row], parameters[row] = True, "ok", arc, u
    result = {
        "keypoints_roi": points,
        "keypoint_origin": origins,
        "tail_valid": valid,
        "tail_failure_reason": reasons,
        "tail_arc_length_px": length,
        "tail_spline_u": parameters,
        "tail_base_polyline_xy": (
            center.tail_base_xy + center.tail_base_xy.dtype.type(offset)
            if offset else center.tail_base_xy
        ),
        "swim_caudal_anchor_xy": (
            anchor.point_xy + anchor.point_xy.dtype.type(offset)
            if offset else anchor.point_xy
        ),
        "training_eligible": np.zeros(n, dtype=bool),
    }
    if accepted is not None:
        # This records the physical limitation even when all visible stations
        # pass the unchanged inside-body check. It never claims anatomical tip.
        result["tail_tip_truncated"] = accepted & valid
        result["tail_visible_endpoint_accepted"] = accepted.copy()
    if include_snout:
        snout_valid = snout.valid & np.isfinite(snout.point_xy).all(axis=1)
        inside = (
            (snout.point_xy >= 0).all(axis=1)
            & (snout.point_xy[:, 0] < w)
            & (snout.point_xy[:, 1] < h)
        )
        snout_reasons = _decode_reason_rows(snout.failure_reason_bytes).copy()
        snout_reasons[snout_valid & ~inside] = "snout_outside_crop"
        snout_valid &= inside
        points[snout_valid, snout_index] = snout.point_xy[snout_valid]
        if offset:
            points[snout_valid, snout_index] += points.dtype.type(offset)
        origins[snout_valid, snout_index] = ORIGIN_CODES["mask_derived"]
        result.update(
            {
                "snout_valid": snout_valid,
                "snout_failure_reason_bytes": encode_reason_bytes(snout_reasons),
            }
        )
    return result
