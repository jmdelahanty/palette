"""Boxes centred on a reviewed mask's centre: seeding, the record, and acceptance.

The store is built by the training-store chain's own step code and carries a
seeded, editable, reviewed mask run in the shape the seed chain writes
(``test_native_mask_tail_chain_store`` helpers).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    REVIEW_BASIS_DERIVED_FROM_MASKS,
    SOURCE_KEYPOINT_ANCHOR_ATTR,
    SOURCE_MASK_ANCHOR_ATTR,
    WRITTEN_BOXES_KEY,
    ReviewBasisError,
    review_basis_evidence,
    written_boxes_record,
)
from fisheye.shared import subject_mask_seed_validity as seed_validity
from fisheye.shared.detect_review_box_binding import (
    BOX_BINDING_ATTR,
    BOX_BINDING_SCHEMA_VERSION,
    BOX_BINDING_STATUS_KEY,
)
from fisheye.shared.mask_geometry import mask_pixel_centroid
from fisheye.training import mask_centroid_anchor
from fisheye.shared.mask_row_pixel_digest import ROW_PIXEL_DIGEST_RULE, read_row_pixel_digests
from fisheye.training.mask_tail_keypoints import (
    MASK_HEAD_POINT_METHOD,
    mask_centroid_head_points,
)
from fisheye.training.native_mask_tail_review import read_native_source
from fisheye.tune import detect_review_backend as backend
from fisheye.tune import refined_subject_mask_review as review_mod
from fisheye.utils import accept_detect_review
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as seed
from fisheye.utils.validate_refined_detect_run import validate_refined_detect_run

from tests.unit.fisheye import test_native_mask_tail_chain_store as mask_fx
from tests.unit.fisheye import test_seed_refined_detect_from_keypoint_anchor as keypoint_fx
from tests.unit.fisheye import test_training_store_chain as chain_fx
from tests.unit.fisheye.test_native_mask_tail_chain_store import (  # noqa: F401  (fixtures)
    chain_store,
)
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,
    no_registry,
)

MASK_RUN = mask_fx.EDIT_RUN
NEW_RUN = "refined_swim_bladder_boxes_from_masks_v1"
SWIM = mask_fx.SEED_LABELS.index("swim_bladder")
BODY = mask_fx.SEED_LABELS.index("subject_body")
# The fixture camera frame is 120 wide and 90 high; its three accepted boxes
# are 20 x 20 px. Each crop is 128 x 128 px, larger than the frame, so its
# corner is off the frame and the swim bladder drawn here lands inside it.
FRAME_W, FRAME_H = 120.0, 90.0
# Where each row's swim bladder is drawn in its crop: (x0, y0, x1, y1), half open.
SWIM_RECTS = [(70, 60, 76, 66), (80, 70, 83, 80), (90, 62, 97, 65)]


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _draw_swim(store: Path, row: int, rect) -> None:
    """A person redraws one row's swim bladder and applies it."""

    edit = _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]
    pixels = np.zeros(edit["masks_roi"].shape[2:], dtype=np.uint8)
    if rect is not None:
        x0, y0, x1, y1 = rect
        pixels[y0:y1, x0:x1] = 1
    edit["masks_roi"][row, SWIM] = pixels
    applied = np.asarray(edit["edit_applied"][:])
    applied[row, SWIM] = True
    edit["edit_applied"][:] = applied


def _set_review(store: Path, component: str, state: str, *, method: str = "manual") -> None:
    """What the mask editor does when a person sets a component's review state."""

    parent = _open(store, "r+")["refined_subject_masks_runs"]
    review_mod.apply_component_review_status(
        parent, MASK_RUN, parent[MASK_RUN], component_name=component, state=state,
        method=method, intended_use="training", reviewer="reviewer", notes=None,
        zarr_path=str(store),
    )


def _mask_store(store: Path, *, empty=(), rects=SWIM_RECTS, approve: bool = True) -> Path:
    root = _open(store, "r+")
    root.attrs["sampled_training_base_publication"] = {"publication_status": "complete"}
    valid = mask_fx.write_seed_run(store, chain_fx.CROP_RUN, empty=empty)
    mask_fx.write_editable_run(store, valid)
    for row, rect in enumerate(rects):
        if (row, "swim_bladder") not in empty:
            _draw_swim(store, row, rect)
    if approve:
        mask_fx.approve_all(store)
    return store


def _seed(store: Path, **overrides):
    arguments = dict(
        anchor="swim_bladder", run_name=NEW_RUN, anchor_source="masks", mask_run=MASK_RUN
    )
    arguments.update(overrides)
    return seed.seed_refined_detect_from_keypoint_anchor(store, **arguments)


def _tree_bytes(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _accept(store: Path, capsys, *, basis: str | None = REVIEW_BASIS_DERIVED_FROM_MASKS,
            run: str = NEW_RUN) -> tuple[int, dict]:
    capsys.readouterr()
    arguments = [
        str(store), "--refined-run", run, "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ]
    if basis is not None:
        arguments += ["--method", "algorithmic", "--notes", "Accepted on the user's decision.",
                      "--review-basis", basis]
    code = accept_detect_review.main(arguments)
    return code, json.loads(capsys.readouterr().out)


def _status(store: Path, run: str = NEW_RUN):
    return _open(store)["refined_detect_runs"][run].attrs.get("detect_review_status")


def _expected_centres(store: Path) -> np.ndarray:
    """Crop corner plus the centre of the drawn rectangle, in camera pixels."""

    origin = np.asarray(
        _open(store)["crop_runs"][chain_fx.CROP_RUN]["roi_coordinates_full"][:], dtype=np.float64
    )
    centre = np.asarray(
        [((x0 + x1) / 2.0, (y0 + y1) / 2.0) for x0, y0, x1, y1 in SWIM_RECTS], dtype=np.float64
    )
    return origin + centre


def test_one_point_can_be_asked_of_the_mask_centre_rule_and_is_the_same_point() -> None:
    masks = np.repeat(mask_fx._fish()[None], 2, axis=0)
    masks[1, SWIM] = 0
    every = mask_centroid_head_points(masks, mask_fx.SEED_LABELS)
    one = mask_centroid_head_points(
        masks[:, [SWIM]], ("swim_bladder",), point_labels=("swim_bladder",)
    )
    assert one.shape == (2, 1, 2)
    np.testing.assert_array_equal(one[:, 0], every[:, 0])
    assert np.isnan(one[1]).all()
    with pytest.raises(ValueError, match="need the mask channels swim_bladder; missing"):
        mask_centroid_head_points(masks[:, [BODY]], ("subject_body",), point_labels=("swim_bladder",))


def test_a_dry_run_reports_the_boxes_and_writes_nothing(chain_store, no_registry) -> None:
    store = _mask_store(chain_store)
    before = _tree_bytes(store)

    report = _seed(store)

    assert report["status"] == "would_write"
    assert (report["anchor_source"], report["mask_run"]) == ("masks", MASK_RUN)
    assert (report["boxes"], report["frames_with_boxes"]) == (3, 3)
    assert report["frames_without_anchor"] == []
    assert report["crop_run"] == chain_fx.CROP_RUN
    assert report["source_refined_run"] == chain_fx.REFINED_RUN
    assert report["box_size_px"] == pytest.approx([20.0, 20.0])
    assert report["mask_component_review_status"]["state"] == "approved"
    assert _tree_bytes(store) == before
    assert not no_registry.exists()


def test_boxes_are_centred_on_the_swim_bladder_mask_centre_on_the_camera_frame(
    chain_store, no_registry, monkeypatch, capsys
) -> None:
    store = _mask_store(chain_store)
    accepted = store / "refined_detect_runs" / chain_fx.REFINED_RUN
    masks_dir = store / "refined_subject_masks_runs" / MASK_RUN
    crops = store / "crop_runs" / chain_fx.CROP_RUN
    untouched = [_tree_bytes(folder) for folder in (accepted, masks_dir, crops)]

    report = _seed(store, apply=True)

    assert report["status"] == "written"
    identity = validate_refined_detect_run(
        store, refined_family_path="refined_detect_runs", run_name=NEW_RUN,
        require_source_detect_exists=False,
    )
    assert identity["status"] == "ok" and identity["identity_validation"]["ok"] is True
    root = _open(store)
    run = root["refined_detect_runs"][NEW_RUN]
    instances = run["instances"]
    boxes = np.asarray(instances["bbox_norm_coords"][:], dtype=np.float64)
    expected = _expected_centres(store)
    # The rectangles are drawn so that no 20 px box crosses the frame edge.
    assert report["boxes_cut_at_frame_edge"] == 0
    assert boxes[:, :2] * [FRAME_W, FRAME_H] == pytest.approx(expected, abs=1e-4)
    assert boxes[:, 2:] == pytest.approx(np.tile([20 / FRAME_W, 20 / FRAME_H], (3, 1)), abs=1e-6)
    assert np.asarray(instances["frame_indices"][:]).tolist() == [0, 1, 2]
    assert not np.asarray(instances["manual_edit_flags"][:]).any()

    # The same point as native_mask_tail_review --head-source masks takes for
    # the swim bladder of the same row, on the same crop corner.
    arrays, labels, binding = read_native_source(store, mask_run=MASK_RUN, head_source="masks")
    head = np.asarray(arrays["head_keypoints_roi"])[:, 0]
    source = mask_centroid_anchor.read_mask_anchors(
        root, mask_run=MASK_RUN, component="swim_bladder"
    )
    np.testing.assert_array_equal(source["points_roi"], head.astype(np.float64))
    assert binding["head_point_method"] == MASK_HEAD_POINT_METHOD
    on_frame = np.asarray(arrays["source_roi_coordinates_full"], dtype=np.float64) + head
    assert boxes[:, :2] * [FRAME_W, FRAME_H] == pytest.approx(on_frame, abs=1e-4)
    # And it is the pixel centroid plus half a pixel.
    pixels = np.asarray(root[f"refined_subject_masks_runs/{MASK_RUN}/masks_roi"][:, SWIM])
    for row in range(3):
        np.testing.assert_allclose(head[row], mask_pixel_centroid(pixels[row]) + 0.5)

    # An unreviewed candidate with a mask record and no keypoint record.
    assert run.attrs["stage_selector_eligible"] is False
    assert "detect_review_status" not in run.attrs
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert root["refined_detect_runs"].attrs.get(selector) != NEW_RUN
    assert SOURCE_KEYPOINT_ANCHOR_ATTR not in run.attrs
    record = run.attrs[SOURCE_MASK_ANCHOR_ATTR]
    assert record["schema_id"] == "palette.refined_detect_mask_anchor_boxes"
    assert record["schema_version"] == 1
    assert record["review_state"] == "unreviewed_candidate"
    assert record["anchor_source_kind"] == "reviewed_subject_mask_centroid"
    assert (record["anchor"], record["mask_component"]) == ("swim_bladder", "swim_bladder")
    assert record["mask_run"] == f"refined_subject_masks_runs/{MASK_RUN}"
    assert record["crop_run"] == f"crop_runs/{chain_fx.CROP_RUN}"
    assert record["crop_origin_array"] == "roi_coordinates_full"
    assert record["source_refined_run"] == f"refined_detect_runs/{chain_fx.REFINED_RUN}"
    assert record["centroid_rule"] == MASK_HEAD_POINT_METHOD
    assert record["mask_row_validity_rule"] == "supervised_where_seed_valid_or_edit_applied"
    seen = record["mask_component_review_status"]
    assert (seen["state"], seen["method"], seen["intended_use"]) == ("approved", "manual", "training")
    assert (record["box_count"], record["frames_without_anchor"]) == (3, [])
    assert record["size_rule"] == seed.SIZE_RULE and record["edge_rule"] == seed.EDGE_RULE
    # One digest per mask row used, under the mask derivation row digest rule.
    mask = root[f"refined_subject_masks_runs/{MASK_RUN}"]
    digests = read_row_pixel_digests(
        mask["masks_roi"], tuple(mask_fx.SEED_LABELS), ("swim_bladder",), [0, 1, 2]
    )
    assert record["mask_rows"]["digest_rule"] == ROW_PIXEL_DIGEST_RULE
    assert record["mask_rows"]["channels"] == ["swim_bladder"]
    assert record["mask_rows"]["rows"] == [0, 1, 2]
    assert record["mask_rows"]["row_sha256"] == [digests[row] for row in range(3)]
    assert record[WRITTEN_BOXES_KEY] == written_boxes_record(
        instances["frame_indices"][:], instances["bbox_norm_coords"][:]
    )
    assert run.attrs["operations"] == ["mask_anchor_box_seed"]

    # The accepted review, the masks and the crops are byte for byte as they were.
    assert [_tree_bytes(folder) for folder in (accepted, masks_dir, crops)] == untouched
    with pytest.raises(ValueError, match="already exists"):
        _seed(store, apply=True)
    assert not no_registry.exists()


def test_a_box_that_would_cross_the_frame_edge_is_cut_at_the_edge(chain_store) -> None:
    store = _mask_store(chain_store)
    origin = _open(store, "r+")["crop_runs"][chain_fx.CROP_RUN]["roi_coordinates_full"]
    values = np.asarray(origin[:])
    values[2] = (-90, -60)  # row 2's swim bladder, centred at (93.5, 63.5), lands at (3.5, 3.5)
    origin[:] = values

    report = _seed(store, apply=True)

    assert report["boxes_cut_at_frame_edge"] == 1
    box = np.asarray(_open(store)["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"][2])
    # Centred on (3.5, 3.5), a 20 px box runs from -6.5 to 13.5 both ways.
    assert box == pytest.approx(
        [6.75 / FRAME_W, 6.75 / FRAME_H, 13.5 / FRAME_W, 13.5 / FRAME_H], abs=1e-6
    )


@pytest.mark.parametrize(
    ("review", "message"),
    [
        (("needs_review", "manual"), "not approved by a person for training .state needs_review"),
        (("pending", "manual"), "not approved by a person for training .state pending"),
        (("approved", "algorithmic"), "not approved by a person for training .state approved, method algorithmic"),
    ],
)
def test_masks_nobody_approved_are_refused(chain_store, review, message: str) -> None:
    store = _mask_store(chain_store)
    _set_review(store, "swim_bladder", review[0], method=review[1])
    before = _tree_bytes(store)
    with pytest.raises(ValueError, match=message):
        _seed(store, apply=True)
    assert _tree_bytes(store) == before


def test_the_other_components_need_not_be_approved(chain_store) -> None:
    store = _mask_store(chain_store)
    _set_review(store, "eye_left", "needs_review")
    assert _seed(store)["status"] == "would_write"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"mask_run": "absent"}, "has no refined_subject_masks_runs/absent"),
        ({"mask_run": "latest"}, "has no refined_subject_masks_runs/latest"),
        ({"mask_run": None}, "Name the approved refined subject-mask run with --mask-run"),
        ({"keypoints_run": "head_reviewed_v1"}, "reads no keypoint run"),
        ({"source_refined_run": chain_fx.REFINED_RUN}, "--source-refined-run is for recovered stores"),
        ({"anchor": "eye_left"}, "'eye_left' is not offered"),
        ({"anchor_source": "both"}, "Unknown anchor source 'both'"),
        ({"anchor_source": "keypoints", "keypoints_run": "x"}, "belong to --anchor-source masks"),
    ],
)
def test_the_mask_source_is_named_explicitly_and_alone(chain_store, options, message: str) -> None:
    store = _mask_store(chain_store)
    before = _tree_bytes(store)
    with pytest.raises(ValueError, match=message):
        _seed(store, apply=True, **options)
    assert _tree_bytes(store) == before


def test_a_row_without_a_reviewed_mask_stops_the_run_and_is_listed(chain_store) -> None:
    # Row 1's seed was empty and nobody drew it; approving the component did
    # not make it a reviewed row.
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")])
    before = _tree_bytes(store)

    with pytest.raises(ValueError) as refused:
        _seed(store, apply=True)

    message = str(refused.value)
    assert "1 of 3 accepted boxes have no reviewed 'swim_bladder' mask centre" in message
    assert "mask_row_not_reviewed: frames [1]" in message
    assert "so that no frame loses its box" in message
    assert _tree_bytes(store) == before

    # A person draws the swim bladder and applies it: the row is reviewed.
    _draw_swim(store, 1, SWIM_RECTS[1])
    report = _seed(store, apply=True)
    assert (report["status"], report["boxes"], report["frames_without_anchor"]) == ("written", 3, [])


def test_a_reviewed_but_empty_mask_has_no_centre_and_stops_the_run(chain_store) -> None:
    store = _mask_store(chain_store)
    _draw_swim(store, 2, None)  # a person erased it and applied
    before = _tree_bytes(store)
    with pytest.raises(ValueError, match=r"mask_empty: frames \[2\]"):
        _seed(store, apply=True)
    assert _tree_bytes(store) == before


def test_stray_pixels_of_an_unreviewed_row_are_never_an_anchor(chain_store) -> None:
    store = _mask_store(chain_store, empty=[(0, "swim_bladder")])
    edit = _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]
    edit["masks_roi"][0, SWIM, 10:12, 10:12] = 1  # pixels, but no applied edit
    source = mask_centroid_anchor.read_mask_anchors(
        _open(store), mask_run=MASK_RUN, component="swim_bladder"
    )
    assert np.isnan(source["points_roi"][0]).all()
    assert source["no_anchor_reason"] == ["mask_row_not_reviewed", None, None]


def test_a_seeded_run_whose_validity_was_changed_is_refused(chain_store) -> None:
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")])
    edit = _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]
    edit["seed_valid"][:] = np.ones(edit["seed_valid"].shape, dtype=bool)
    with pytest.raises(ValueError, match="seed validity cannot be read"):
        _seed(store, apply=True)


def test_frames_without_an_anchor_can_be_left_for_the_box_app_and_a_review_session(
    chain_store, monkeypatch, capsys
) -> None:
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")])

    report = _seed(store, apply=True, leave_frames_without_anchor=True)

    assert (report["status"], report["boxes"], report["frames_with_boxes"]) == ("written", 2, 2)
    assert report["frames_without_anchor"] == [
        {"source_box_row": 1, "frame_index": 1, "mask_row": 1, "reason": "mask_row_not_reviewed"}
    ]
    run = _open(store)["refined_detect_runs"][NEW_RUN]
    assert np.asarray(run["instances/frame_indices"][:]).tolist() == [0, 2]
    record = run.attrs[SOURCE_MASK_ANCHOR_ATTR]
    assert (record["box_count"], record["source_box_rows"]) == (2, [0, 2])
    assert record["mask_rows"]["rows"] == [0, 2]
    assert record["frames_without_anchor"] == report["frames_without_anchor"]
    expected = _expected_centres(store)[[0, 2]]
    boxes = np.asarray(run["instances/bbox_norm_coords"][:], dtype=np.float64)
    assert boxes[:, :2] * [FRAME_W, FRAME_H] == pytest.approx(expected, abs=1e-4)

    # Never accepted on the masks' review: one frame has no box.
    code, out = _accept(store, capsys)
    assert code == 1 and "written without a box for 1 frame" in out["error"]
    assert _status(store) is None

    # The box app: a session over the run, where the frame is still undecided.
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    session = backend.resolve_review_context(str(store), refined_run=NEW_RUN, include_all=True)
    guard = backend.detect_frame_review_completion_guard(session)
    assert (guard["ready"], guard["unresolved_frames"]) == (False, [1])
    code, out = _accept(store, capsys, basis=None)
    assert code == 1 and "unresolved frames include [1] (1 total)" in out["error"], out
    assert _status(store) is None

    # A person draws the box for that frame in the box app.
    position = int(np.flatnonzero(np.asarray(session.review_rows) == 1)[0])
    result = backend.apply_detection_collection(
        session, position=position,
        detections=[{"instance_key": None, "bbox_norm": [0.5, 0.5, 0.15, 0.2], "class_id": 0}],
    )
    assert result["added"] == 1
    assert backend.detect_frame_review_completion_guard(session)["ready"] is True

    # Still not on the masks' review; accepted as a reviewed run.
    code, out = _accept(store, capsys)
    assert code == 1 and "written without a box for 1 frame" in out["error"]
    code, out = _accept(store, capsys, basis=None)
    assert code == 0, out
    status = _status(store)
    assert status["state"] == "approved" and "review_basis" not in status
    assert status["selector_ineligible_candidate_receipt"]["positive_frame_count"] == 3


def test_acceptance_on_the_masks_holds_only_while_boxes_masks_and_review_are_as_seeded(
    chain_store, capsys
) -> None:
    store = _mask_store(chain_store)
    _seed(store, apply=True)
    root = _open(store, "r+")
    boxes = root["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"]
    masks = root[f"refined_subject_masks_runs/{MASK_RUN}/masks_roi"]

    # A box moved after seeding, as the box app would.
    written = np.asarray(boxes[:])
    edited = written.copy()
    edited[1, 0] += 0.01
    boxes[:] = edited
    code, out = _accept(store, capsys)
    assert code == 1 and "not the boxes its tool placed on the reviewed mask centres" in out["error"]
    boxes[:] = written

    # One swim-bladder pixel of row 2 corrected after seeding.
    pixel = int(masks[2, SWIM, 62, 97])
    masks[2, SWIM, 62, 97] = 1 - pixel
    code, out = _accept(store, capsys)
    assert code == 1, out
    assert "1 of 3 'swim_bladder' mask rows" in out["error"]
    assert "changed after the boxes were placed on them: rows [2]" in out["error"]
    masks[2, SWIM, 62, 97] = pixel

    # Another component's pixels are not what the boxes were placed on.
    body = int(masks[0, BODY, 0, 0])
    masks[0, BODY, 0, 0] = 1 - body

    # The component set back to needs review.
    _set_review(store, "swim_bladder", "needs_review")
    code, out = _accept(store, capsys)
    assert code == 1 and "not approved by a person for training (state needs_review" in out["error"]
    assert _status(store) is None

    # Approved again with nothing changed, the same run is accepted.
    _set_review(store, "swim_bladder", "approved")
    code, out = _accept(store, capsys)
    assert code == 0, out
    status = _status(store)
    assert (status["state"], status["method"]) == ("approved", "algorithmic")
    assert status["review_basis"] == REVIEW_BASIS_DERIVED_FROM_MASKS
    evidence = status["review_basis_evidence"]
    record = _open(store)["refined_detect_runs"][NEW_RUN].attrs[SOURCE_MASK_ANCHOR_ATTR]
    assert evidence["run_record"] == SOURCE_MASK_ANCHOR_ATTR
    assert evidence["mask_run"] == f"refined_subject_masks_runs/{MASK_RUN}"
    assert evidence["mask_component"] == "swim_bladder"
    assert evidence["mask_component_review_status_at_acceptance"]["state"] == "approved"
    assert evidence["mask_rows_at_acceptance"]["rows_sha256"] == record["mask_rows"]["rows_sha256"]
    assert evidence["boxes_at_acceptance"] == record[WRITTEN_BOXES_KEY]
    assert evidence["frames_reviewed_at_acceptance"] is False
    assert status["selector_ineligible_candidate_receipt"]["positive_frame_count"] == 3


def test_a_mask_row_that_stops_being_a_reviewed_row_is_refused(chain_store, capsys) -> None:
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")])
    _draw_swim(store, 1, SWIM_RECTS[1])
    _seed(store, apply=True)
    edit = _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]
    applied = np.asarray(edit["edit_applied"][:])
    applied[1, SWIM] = False
    edit["edit_applied"][:] = applied

    code, out = _accept(store, capsys)

    assert code == 1 and "no longer reviewed rows" in out["error"] and "rows [1]" in out["error"]


def test_a_mask_run_is_never_accepted_on_the_keypoints_nor_a_keypoint_run_on_the_masks(
    chain_store, tmp_path, monkeypatch, capsys
) -> None:
    store = _mask_store(chain_store)
    _seed(store, apply=True)

    code, out = _accept(store, capsys, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS)
    assert code == 1
    assert "carries no palette.refined_detect_keypoint_anchor_boxes record" in out["error"]
    assert _status(store) is None

    # The basis is one entry of the shared table: the shared reader checks it.
    run = _open(store)["refined_detect_runs"][NEW_RUN]
    evidence = review_basis_evidence(run, REVIEW_BASIS_DERIVED_FROM_MASKS, root=_open(store))
    assert evidence["run_record"] == SOURCE_MASK_ANCHOR_ATTR
    with pytest.raises(ReviewBasisError, match="carries no palette.refined_detect_keypoint"):
        review_basis_evidence(run, REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, root=_open(store))

    other = tmp_path / "keypoints"
    other.mkdir()
    keypoint_store = keypoint_fx._store(other, monkeypatch)
    keypoint_fx._seed(keypoint_store, apply=True)
    code, out = _accept(
        keypoint_store, capsys, basis=REVIEW_BASIS_DERIVED_FROM_MASKS, run=keypoint_fx.NEW_RUN
    )
    assert code == 1
    assert "carries no palette.refined_detect_mask_anchor_boxes record" in out["error"]
    assert _status(keypoint_store, keypoint_fx.NEW_RUN) is None


def test_a_mask_record_renamed_to_the_keypoint_record_is_still_refused(chain_store, capsys) -> None:
    store = _mask_store(chain_store)
    _seed(store, apply=True)
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR] = dict(run.attrs[SOURCE_MASK_ANCHOR_ATTR])

    code, out = _accept(store, capsys, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS)

    assert code == 1 and "carries no palette.refined_detect_keypoint_anchor_boxes record" in out["error"]


def test_the_command_takes_the_mask_source_and_is_a_dry_run_unless_told_to_apply(
    chain_store, capsys
) -> None:
    store = _mask_store(chain_store)
    capsys.readouterr()
    assert seed.main([str(store), "--anchor-source", "masks", "--mask-run", MASK_RUN,
                      "--run-name", NEW_RUN, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["anchor_source"], report["anchor"], report["boxes"]) == (
        "would_write", "masks", "swim_bladder", 3
    )
    assert NEW_RUN not in _open(store)["refined_detect_runs"]


# --------------------------------------------------------------------------
# the centre must be on the swim bladder

def _draw_pixels(store: Path, row: int, pixels: np.ndarray) -> None:
    """A person redraws one row's swim bladder as these pixels and applies it."""

    edit = _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]
    edit["masks_roi"][row, SWIM] = pixels.astype(np.uint8)
    applied = np.asarray(edit["edit_applied"][:])
    applied[row, SWIM] = True
    edit["edit_applied"][:] = applied


def _blobs(*centres_xy, half: int = 3) -> np.ndarray:
    pixels = np.zeros((mask_fx.ROI, mask_fx.ROI), dtype=np.uint8)
    for x, y in centres_xy:
        pixels[y - half:y + half, x - half:x + half] = 1
    return pixels


def _ring() -> np.ndarray:
    yy, xx = np.mgrid[: mask_fx.ROI, : mask_fx.ROI]
    distance = np.hypot(xx - 73, yy - 63)
    return ((distance >= 5) & (distance <= 8)).astype(np.uint8)


def _edge_blob() -> np.ndarray:
    pixels = np.zeros((mask_fx.ROI, mask_fx.ROI), dtype=np.uint8)
    pixels[60:66, 0:6] = 1  # cut off by the left edge of the crop
    return pixels


SHAPE_CASES = [
    # Two pieces: the mean of their pixels, (48.0, 43.0), is on water.
    (_blobs((73, 63), (23, 23)), "mask_not_one_component"),
    # One piece that is cut off by the crop's edge.
    (_edge_blob(), "mask_touches_crop_border"),
    # One whole piece whose centre falls in its hole.
    (_ring(), "mask_centre_not_on_mask"),
]


@pytest.mark.parametrize(("pixels", "reason"), SHAPE_CASES, ids=[case[1] for case in SHAPE_CASES])
def test_a_mask_whose_centre_is_not_on_the_swim_bladder_gives_no_anchor(
    chain_store, pixels: np.ndarray, reason: str
) -> None:
    store = _mask_store(chain_store)
    _draw_pixels(store, 1, pixels)
    source = mask_centroid_anchor.read_mask_anchors(
        _open(store), mask_run=MASK_RUN, component="swim_bladder"
    )
    assert source["no_anchor_reason"] == [None, reason, None]
    assert np.isnan(source["points_roi"][1]).all() and np.isfinite(source["points_roi"][[0, 2]]).all()
    before = _tree_bytes(store)

    with pytest.raises(ValueError, match=rf"{reason}: frames \[1\]"):
        _seed(store, apply=True)
    assert _tree_bytes(store) == before

    # Left for the box app like the other reasons.
    report = _seed(store, apply=True, leave_frames_without_anchor=True)
    assert (report["boxes"], report["frames_with_boxes"]) == (2, 2)
    assert report["frames_without_anchor"] == [
        {"source_box_row": 1, "frame_index": 1, "mask_row": 1, "reason": reason}
    ]
    record = _open(store)["refined_detect_runs"][NEW_RUN].attrs[SOURCE_MASK_ANCHOR_ATTR]
    assert record["mask_rows"]["rows"] == [0, 2]


def test_the_two_blob_centre_would_have_been_on_water() -> None:
    pixels = _blobs((73, 63), (23, 23))
    centre = mask_pixel_centroid(pixels) + 0.5
    np.testing.assert_allclose(centre, [48.0, 43.0])
    assert pixels[int(centre[1]), int(centre[0])] == 0
    # A whole, single piece away from the edge keeps its anchor.
    assert mask_centroid_anchor._mask_shape_reason(_blobs((73, 63)), np.array([73.0, 63.0])) is None
    # The pixel that holds the centre is the one tested, not a neighbour: a
    # single pixel (50, 40) has its centre at (50.5, 40.5), inside itself.
    one = np.zeros((mask_fx.ROI, mask_fx.ROI), dtype=np.uint8)
    one[40, 50] = 1
    np.testing.assert_allclose(mask_pixel_centroid(one) + 0.5, [50.5, 40.5])
    assert mask_centroid_anchor._mask_shape_reason(one, mask_pixel_centroid(one) + 0.5) is None
    assert mask_centroid_anchor._mask_shape_reason(one, np.array([51.5, 41.5])) == "mask_centre_not_on_mask"
    # Pieces that touch only at a corner are one 8-connected piece.
    diagonal = _blobs((70, 60), (76, 66))
    assert mask_centroid_anchor._mask_shape_reason(diagonal, mask_pixel_centroid(diagonal) + 0.5) is None


# --------------------------------------------------------------------------
# refusals of the mask source

def _mask_group(store: Path):
    return _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]


def _incomplete(store: Path) -> None:
    _mask_group(store).attrs["palette_run_completion_status"] = "running"


def _channel_unavailable(store: Path) -> None:
    group = _mask_group(store)
    available = np.asarray(group["available_channels"][:])
    available[SWIM] = False
    group["available_channels"][:] = available


def _value_two(store: Path) -> None:
    _mask_group(store)["masks_roi"][0, SWIM, 62, 72] = 2


def _frames_of_other_rows(store: Path) -> None:
    group = _mask_group(store)
    group["frame_indices"][:] = np.asarray(group["frame_indices"][:])[::-1]


def _crop_row_twice(store: Path) -> None:
    group = _mask_group(store)
    rows = np.asarray(group["source_crop_row_ids"][:])
    rows[1] = rows[0]
    group["source_crop_row_ids"][:] = rows


def _crop_row_twice_with_its_frame(store: Path) -> None:
    # Two mask rows that both claim crop row 0, frame and all.
    group = _mask_group(store)
    rows = np.asarray(group["source_crop_row_ids"][:])
    frames = np.asarray(group["frame_indices"][:])
    rows[1], frames[1] = rows[0], frames[0]
    group["source_crop_row_ids"][:] = rows
    group["frame_indices"][:] = frames


def _crop_origin_off_the_frame(store: Path) -> None:
    origin = _open(store, "r+")["crop_runs"][chain_fx.CROP_RUN]["roi_coordinates_full"]
    values = np.asarray(origin[:])
    values[0] = (200, 0)
    origin[:] = values


def _crops_not_at_camera_scale(store: Path) -> None:
    sizes = _open(store, "r+")["crop_runs"][chain_fx.CROP_RUN]["roi_sizes_full"]
    sizes[:] = np.full(sizes.shape, mask_fx.ROI // 2, dtype=sizes.dtype)


def _no_crop_origins(store: Path) -> None:
    del _open(store, "r+")["crop_runs"][chain_fx.CROP_RUN]["roi_coordinates_full"]


SOURCE_REFUSALS = [
    (_incomplete, "is not a complete run"),
    (_channel_unavailable, "does not declare its 'swim_bladder' channel available"),
    (_value_two, "masks must hold only 0 and 1"),
    (_frames_of_other_rows, "rows do not match the rows of crop run"),
    (_crop_row_twice, "rows do not match the rows of crop run"),
    (_crop_row_twice_with_its_frame, "rows do not match the rows of crop run"),
    (_crop_origin_off_the_frame, "1 reviewed mask row.s. put 'swim_bladder' outside the camera frame"),
    (_crops_not_at_camera_scale, "is not stored at camera scale as one square size"),
    (_no_crop_origins, "does not record where its crops sit in the camera frame"),
]


@pytest.mark.parametrize(
    ("change", "message"), SOURCE_REFUSALS, ids=[case[0].__name__.strip("_") for case in SOURCE_REFUSALS]
)
def test_a_mask_run_that_cannot_place_a_reviewed_centre_on_the_frame_is_refused(
    chain_store, change, message: str
) -> None:
    store = _mask_store(chain_store)
    change(store)
    before = _tree_bytes(store)
    with pytest.raises(ValueError, match=message):
        _seed(store, apply=True)
    assert _tree_bytes(store) == before


def test_the_mask_source_is_not_offered_on_a_recovered_store(tmp_path: Path, capsys) -> None:
    from tests.unit.fisheye import test_recovered_training_frame_base as recovered

    store = recovered._store_with_accepted_boxes(tmp_path, capsys)
    with pytest.raises(ValueError, match="not offered on a recovered store"):
        seed.seed_refined_detect_from_keypoint_anchor(
            store, anchor="swim_bladder", run_name=NEW_RUN, anchor_source="masks",
            mask_run=MASK_RUN,
        )


def _add_target_valid(store: Path, valid: np.ndarray) -> None:
    _mask_group(store).create_array("target_valid_channels", data=valid)


def test_a_runs_own_target_valid_channels_is_not_ignored(chain_store) -> None:
    store = _mask_store(chain_store)
    valid = np.ones((3, len(mask_fx.SEED_LABELS)), dtype=bool)
    valid[1, SWIM] = False
    _add_target_valid(store, valid)

    with pytest.raises(ValueError, match=r"mask_row_not_reviewed: frames \[1\]"):
        _seed(store, apply=True)

    report = _seed(store, apply=True, leave_frames_without_anchor=True)
    record = _open(store)["refined_detect_runs"][NEW_RUN].attrs[SOURCE_MASK_ANCHOR_ATTR]
    assert report["boxes"] == 2
    assert record["mask_row_validity_rule"] == (
        "supervised_where_seed_valid_or_edit_applied+target_valid_channels"
    )


def _mark_absent(store: Path, component: str, row: int) -> None:
    """A person states that a part is out of view on one row: the real mark writer."""

    edit = _mask_group(store)
    channel = mask_fx.SEED_LABELS.index(component)
    empty = np.asarray(edit["masks_roi"][row, channel])
    assert not empty.any()
    assert seed_validity.write_marked_absent(
        edit, component_name=component, rows=[row], masks=empty[np.newaxis], flags=[True]
    ) is True


def test_the_record_names_the_rule_with_the_absent_mark_when_a_mark_made_a_row_reviewed(
    chain_store,
) -> None:
    # Row 1's seed swim bladder was empty and nobody drew it: not a reviewed row.
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")], approve=False)
    mask_fx.approve_all(store)
    source = mask_centroid_anchor.read_mask_anchors(
        _open(store), mask_run=MASK_RUN, component="swim_bladder"
    )
    assert source["validity_rule"] == seed_validity.EXPORT_RULE
    assert source["no_anchor_reason"] == [None, "mask_row_not_reviewed", None]

    # A person marks it absent. The row is now a reviewed row, by the rule
    # with the mark, and an empty one: it has no centre.
    _mark_absent(store, "swim_bladder", 1)
    source = mask_centroid_anchor.read_mask_anchors(
        _open(store), mask_run=MASK_RUN, component="swim_bladder"
    )
    assert source["validity_rule"] == seed_validity.MARKED_ABSENT_RULE
    assert source["no_anchor_reason"] == [None, "mask_empty", None]

    report = _seed(store, apply=True, leave_frames_without_anchor=True)

    record = _record(store)
    # The name the mask export records for the same run, never another string.
    marked = seed_validity.marked_absent_matrix(
        _mask_group(store), stage_group="refined_subject_masks_runs",
        mask_labels=list(mask_fx.SEED_LABELS), rows=3, label="run",
    )
    assert record["mask_row_validity_rule"] == seed_validity.validity_export_rule(marked)
    assert record["mask_row_validity_rule"] == (
        "supervised_where_seed_valid_or_edit_applied_or_marked_absent"
    )
    assert report["frames_without_anchor"] == [
        {"source_box_row": 1, "frame_index": 1, "mask_row": 1, "reason": "mask_empty"}
    ]
    assert record["mask_rows"]["rows"] == [0, 2]


def test_a_mark_on_another_part_names_the_rule_and_the_run_is_accepted_on_the_masks(
    chain_store, capsys
) -> None:
    # The rule is the run's, as the mask export names it: a mark on any part
    # of the run changes its name, here a left eye out of view on row 1.
    store = _mask_store(chain_store, empty=[(1, "eye_left")], approve=False)
    _mark_absent(store, "eye_left", 1)
    mask_fx.approve_all(store)

    report = _seed(store, apply=True)

    assert (report["status"], report["boxes"], report["frames_without_anchor"]) == ("written", 3, [])
    assert _record(store)["mask_row_validity_rule"] == seed_validity.MARKED_ABSENT_RULE
    code, out = _accept(store, capsys)
    assert code == 0, out
    evidence = _status(store)["review_basis_evidence"]
    assert evidence["mask_row_validity_rule"] == seed_validity.MARKED_ABSENT_RULE
    _crop_gate(store)

    # The name in the record says what was true of the mask run when the boxes
    # were placed. It is not compared when the basis is checked: a record
    # that names the rule without the mark is checked by its rows all the same.
    record = _record(store)
    _write_record(store, {**record, "mask_row_validity_rule": seed_validity.EXPORT_RULE})
    evidence = review_basis_evidence(
        _open(store)["refined_detect_runs"][NEW_RUN], REVIEW_BASIS_DERIVED_FROM_MASKS,
        root=_open(store),
    )
    assert evidence["mask_row_validity_rule_when_seeded"] == seed_validity.EXPORT_RULE
    assert evidence["mask_row_validity_rule"] == seed_validity.MARKED_ABSENT_RULE
    # A record without a name is not the tool's record.
    for value in (None, "", 7):
        _write_record(store, {**record, "mask_row_validity_rule": value})
        with pytest.raises(ReviewBasisError, match="does not show boxes placed on the centres"):
            review_basis_evidence(
                _open(store)["refined_detect_runs"][NEW_RUN], REVIEW_BASIS_DERIVED_FROM_MASKS,
                root=_open(store),
            )


def test_a_mark_on_another_part_added_after_the_boxes_were_placed_does_not_stop_the_acceptance(
    chain_store, capsys
) -> None:
    store = _mask_store(chain_store, empty=[(1, "eye_left")])
    _seed(store, apply=True)
    assert _record(store)["mask_row_validity_rule"] == seed_validity.EXPORT_RULE

    _mark_absent(store, "eye_left", 1)

    # No swim-bladder row or pixel changed. The record keeps the name it was
    # written with; the acceptance records that name and the name today.
    code, out = _accept(store, capsys)
    assert code == 0, out
    assert _record(store)["mask_row_validity_rule"] == seed_validity.EXPORT_RULE
    evidence = _status(store)["review_basis_evidence"]
    assert evidence["mask_row_validity_rule_when_seeded"] == seed_validity.EXPORT_RULE
    assert evidence["mask_row_validity_rule"] == seed_validity.MARKED_ABSENT_RULE


def test_target_valid_channels_of_another_shape_is_refused(chain_store) -> None:
    store = _mask_store(chain_store)
    _add_target_valid(store, np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="target_valid_channels is not .rows, channels."):
        _seed(store, apply=True)


def _unequal_boxes(store: Path, sizes_px) -> None:
    """The accepted boxes get unequal sizes, as a review in the box app can leave them."""

    boxes = _open(store, "r+")["refined_detect_runs"][chain_fx.REFINED_RUN]["instances"]["bbox_norm_coords"]
    values = np.asarray(boxes[:])
    values[:, 2:] = np.asarray(sizes_px, dtype=np.float64) / [FRAME_W, FRAME_H]
    boxes[:] = values


def test_the_size_is_the_median_of_the_accepted_boxes_not_the_first_or_the_mean(chain_store) -> None:
    store = _mask_store(chain_store)
    # Widths 12, 30, 18 and heights 26, 10, 14: medians 18 and 14, first box
    # 12 x 26, means 20 x 16.67.
    _unequal_boxes(store, [(12, 26), (30, 10), (18, 14)])

    report = _seed(store, apply=True)

    assert report["box_size_px"] == pytest.approx([18.0, 14.0], abs=1e-4)
    boxes = np.asarray(
        _open(store)["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"][:], dtype=np.float64
    )
    assert boxes[:, 2:] * [FRAME_W, FRAME_H] == pytest.approx(np.tile([18.0, 14.0], (3, 1)), abs=1e-4)
    assert boxes[:, :2] * [FRAME_W, FRAME_H] == pytest.approx(_expected_centres(store), abs=1e-4)


def test_the_size_reads_every_accepted_box_also_one_left_without_an_anchor(chain_store) -> None:
    store = _mask_store(chain_store, empty=[(1, "swim_bladder")])
    _unequal_boxes(store, [(12, 26), (30, 10), (18, 14)])
    report = _seed(store, apply=True, leave_frames_without_anchor=True)
    # The median of all three, not of the two boxes written (15 x 20).
    assert report["box_size_px"] == pytest.approx([18.0, 14.0], abs=1e-4)


# --------------------------------------------------------------------------
# refusals of the acceptance basis

def _seeded(chain_store) -> Path:
    store = _mask_store(chain_store)
    _seed(store, apply=True)
    return store


def _record(store: Path) -> dict:
    return dict(_open(store)["refined_detect_runs"][NEW_RUN].attrs[SOURCE_MASK_ANCHOR_ATTR])


def _write_record(store: Path, record: dict) -> None:
    _open(store, "r+")["refined_detect_runs"][NEW_RUN].attrs[SOURCE_MASK_ANCHOR_ATTR] = record


def test_a_row_rule_that_changed_since_seeding_is_judged_by_the_recorded_rows(
    chain_store, capsys
) -> None:
    store = _seeded(chain_store)
    # The mask run now restricts its rows itself, and leaves out a row a box
    # was placed on: that row is no longer a reviewed row.
    valid = np.ones((3, len(mask_fx.SEED_LABELS)), dtype=bool)
    valid[1, SWIM] = False
    _add_target_valid(store, valid)

    code, out = _accept(store, capsys)

    assert code == 1 and _status(store) is None
    assert "1 mask row(s) the boxes were placed on are no longer reviewed rows" in out["error"]
    assert "rows [1]" in out["error"]

    # The same restriction with every recorded row inside it: the rule has
    # another name than the one recorded, and every row is still a reviewed
    # row with its pixels, which is what is compared.
    _mask_group(store)["target_valid_channels"][:] = np.ones_like(valid)

    code, out = _accept(store, capsys)

    assert code == 0, out
    evidence = _status(store)["review_basis_evidence"]
    assert evidence["mask_row_validity_rule_when_seeded"] == seed_validity.EXPORT_RULE
    assert evidence["mask_row_validity_rule"] == f"{seed_validity.EXPORT_RULE}+target_valid_channels"


def test_an_incomplete_or_unavailable_mask_run_is_refused_at_acceptance(chain_store, capsys) -> None:
    store = _seeded(chain_store)
    _incomplete(store)
    code, out = _accept(store, capsys)
    assert code == 1 and "is not a complete run" in out["error"]
    _mask_group(store).attrs["palette_run_completion_status"] = "complete"

    masks = _mask_group(store)["masks_roi"]
    del _open(store, "r+")[f"refined_subject_masks_runs/{MASK_RUN}"]["masks_roi"]
    code, out = _accept(store, capsys)
    assert code == 1 and "has no dense masks_roi" in out["error"]
    assert _status(store) is None and masks is not None


def test_a_record_whose_row_digests_were_edited_is_refused(chain_store, capsys) -> None:
    store = _seeded(chain_store)
    masks = _mask_group(store)["masks_roi"]
    masks[2, SWIM, 62, 97] = 1 - int(masks[2, SWIM, 62, 97])
    record = _record(store)
    new_digest = read_row_pixel_digests(
        masks, tuple(mask_fx.SEED_LABELS), ("swim_bladder",), [2]
    )[2]

    # The row's digest replaced by the corrected mask's, and nothing else.
    rows = dict(record["mask_rows"])
    rows["row_sha256"] = [*rows["row_sha256"][:2], new_digest]
    _write_record(store, {**record, "mask_rows": rows})
    code, out = _accept(store, capsys)
    assert code == 1 and "does not show boxes placed on the centres" in out["error"]

    # The digest over the rows recomputed too, but not the record's own copy of it.
    from fisheye.shared.reviewed_mask_rows import mask_rows_record

    rebuilt = mask_rows_record("swim_bladder", rows["rows"], rows["row_sha256"])
    _write_record(store, {**record, "mask_rows": rebuilt})
    code, out = _accept(store, capsys)
    assert code == 1 and "does not show boxes placed on the centres" in out["error"]
    assert _status(store) is None

    # The record's own copy recomputed, but not the digest inside mask_rows.
    stale = {**rows, "rows_sha256": record["mask_rows"]["rows_sha256"]}
    _write_record(store, {**record, "mask_rows": stale, "mask_rows_sha256": rebuilt["rows_sha256"]})
    code, out = _accept(store, capsys)
    assert code == 1 and "does not show boxes placed on the centres" in out["error"]

    # Rows not one per box.
    fewer = mask_rows_record("swim_bladder", [0, 1], record["mask_rows"]["row_sha256"][:2])
    _write_record(store, {**record, "mask_rows": fewer, "mask_rows_sha256": fewer["rows_sha256"]})
    code, out = _accept(store, capsys)
    assert code == 1 and "does not show boxes placed on the centres" in out["error"]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"anchor_source_kind": "reviewed_keypoint"},
        {"centroid_rule": "another_rule_v9"},
        {"mask_component": "eye_left", "anchor": "eye_left"},
        {"anchor": "eye_left"},
        {"mask_run": f"subject_mask_runs/{mask_fx.SEED_RUN}"},
    ],
    ids=lambda changes: "+".join(changes),
)
def test_a_record_that_is_not_the_mask_tools_record_is_refused(chain_store, capsys, changes) -> None:
    store = _seeded(chain_store)
    _write_record(store, {**_record(store), **changes})
    code, out = _accept(store, capsys)
    assert code == 1 and "does not show boxes placed on the centres" in out["error"]
    assert _status(store) is None


def test_a_mask_run_that_lost_rows_is_refused(chain_store, capsys) -> None:
    store = _seeded(chain_store)
    record = _record(store)
    from fisheye.shared.reviewed_mask_rows import mask_rows_record

    moved = mask_rows_record("swim_bladder", [0, 1, 7], record["mask_rows"]["row_sha256"])
    _write_record(store, {**record, "mask_rows": moved, "mask_rows_sha256": moved["rows_sha256"]})
    code, out = _accept(store, capsys)
    assert code == 1 and "now has 3 rows; the record names row 7" in out["error"]


# --------------------------------------------------------------------------
# a run accepted on the masks: training set, export and crop gate

def _accepted(chain_store, capsys) -> Path:
    store = _seeded(chain_store)
    code, out = _accept(store, capsys)
    assert code == 0, out
    return store


def _crop_gate(store: Path):
    from fisheye.shared.zarr.training_dataset_composition import (
        validate_training_detection_review_base,
    )

    return validate_training_detection_review_base(
        store, detect_run_id=chain_fx.DETECT_RUN, refined_run_id=NEW_RUN
    )


def test_a_run_accepted_on_the_masks_is_named_exported_and_recorded_with_its_rule(
    chain_store, tmp_path, capsys
) -> None:
    from fisheye.shared.zarr.detect_training_box_source import (
        BOX_SOURCE_KEY,
        BOX_SOURCES_KEY,
        BOXES_COMPARED_WITH_ACCEPTANCE,
    )
    from tests.unit.fisheye import test_prepare_detect_training_named_run as named_fx

    store = _accepted(chain_store, capsys)
    # The run has no detector row of its own; the review it was placed from has.
    assert "source_detect_run" not in _open(store)[f"refined_detect_runs/{NEW_RUN}"].attrs
    assert _crop_gate(store).refined_run_id == NEW_RUN

    manifest_path = named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN)

    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert record["refined_run"] == NEW_RUN
    assert record["review"]["review_basis"] == REVIEW_BASIS_DERIVED_FROM_MASKS
    assert record["review"]["method"] == "algorithmic"
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    stored = _record(store)
    rule = record["box_rule"]
    assert rule["record"] == SOURCE_MASK_ANCHOR_ATTR
    assert rule["schema_id"] == "palette.refined_detect_mask_anchor_boxes"
    assert rule["anchor_source_kind"] == "reviewed_subject_mask_centroid"
    assert rule["mask_run"] == f"refined_subject_masks_runs/{MASK_RUN}"
    assert (rule["anchor"], rule["mask_component"]) == ("swim_bladder", "swim_bladder")
    assert rule["centroid_rule"] == MASK_HEAD_POINT_METHOD
    assert rule["mask_row_validity_rule"] == "supervised_where_seed_valid_or_edit_applied"
    assert rule["mask_rows_sha256"] == stored["mask_rows"]["rows_sha256"]
    assert (rule["size_rule"], rule["edge_rule"]) == (seed.SIZE_RULE, seed.EDGE_RULE)
    assert rule["box_size_norm"] == stored["box_size_norm"]
    assert rule["source_refined_run"] == f"refined_detect_runs/{chain_fx.REFINED_RUN}"
    assert rule["crop_run"] == f"crop_runs/{chain_fx.CROP_RUN}"
    assert "mask_rows" not in rule  # the per-row digests stay on the run

    merged = named_fx._export(tmp_path, manifest_path)
    exported = named_fx._exported_boxes(merged)
    assert exported.tobytes() == named_fx._run_boxes(store, NEW_RUN).astype(exported.dtype).tobytes()
    assert exported.tobytes() != (
        named_fx._run_boxes(store, chain_fx.REFINED_RUN).astype(exported.dtype).tobytes()
    )
    source = merged.attrs["training_export"][BOX_SOURCES_KEY]["sources"][0]
    assert source["refined_run"] == NEW_RUN
    assert source["box_rule"] == rule


def _pixel_changed(store: Path) -> None:
    masks = _mask_group(store)["masks_roi"]
    masks[2, SWIM, 62, 97] = 1 - int(masks[2, SWIM, 62, 97])


def _needs_review(store: Path) -> None:
    _set_review(store, "swim_bladder", "needs_review")


def _box_moved(store: Path) -> None:
    boxes = _open(store, "r+")["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"]
    values = np.asarray(boxes[:])
    values[1, 0] += 0.01
    boxes[:] = values


def _every_mask_replaced(store: Path) -> None:
    masks = _mask_group(store)["masks_roi"]
    for row in range(3):
        masks[row, SWIM] = _blobs((40 + 10 * row, 50))


def _swim_bladder_erased_and_marked_absent(store: Path) -> None:
    """A person states that row 1's swim bladder is out of view: erased, applied, marked."""

    _draw_swim(store, 1, None)
    _mark_absent(store, "swim_bladder", 1)


def _swim_bladder_marked_absent_with_its_pixels_kept(store: Path) -> None:
    # No Palette writer does this (write_marked_absent refuses a drawn mask);
    # the array is written directly.
    edit = _mask_group(store)
    marked = np.zeros(edit["edit_applied"].shape, dtype=bool)
    marked[1, SWIM] = True
    edit.create_array("marked_absent", data=marked)
    edit.attrs["marked_absent_contract"] = seed_validity.marked_absent_contract(mask_fx.SEED_LABELS)


def _recorded_row_left_out_of_target_valid(store: Path) -> None:
    valid = np.ones((3, len(mask_fx.SEED_LABELS)), dtype=bool)
    valid[1, SWIM] = False
    _add_target_valid(store, valid)


AFTER_ACCEPTANCE = [
    (_pixel_changed, "mask rows of .* were changed after the boxes were placed on them: rows .2."),
    # A recorded row marked absent has an empty mask: refused on its pixels.
    (_swim_bladder_erased_and_marked_absent,
     "1 of 3 'swim_bladder' mask rows of .* were changed after the boxes were placed on them: rows .1."),
    (_swim_bladder_marked_absent_with_its_pixels_kept,
     "1 'swim_bladder' mask row.s. of .* the boxes were placed on are marked absent although "
     "their pixels are as recorded: rows .1."),
    (_recorded_row_left_out_of_target_valid,
     "1 mask row.s. the boxes were placed on are no longer reviewed rows of .*, starting with rows .1."),
    (_needs_review, "not approved by a person for training .state needs_review"),
    # The box binding made at acceptance is checked before the basis.
    (_box_moved, "its boxes are not the boxes bound to its approval: 1 of 3 rows differ"),
    (_every_mask_replaced, "3 of 3 'swim_bladder' mask rows .* were changed after the boxes"),
]


@pytest.mark.parametrize(
    ("change", "message"), AFTER_ACCEPTANCE, ids=[case[0].__name__.strip("_") for case in AFTER_ACCEPTANCE]
)
def test_a_change_after_acceptance_is_refused_by_admission_export_and_the_crop_gate(
    chain_store, tmp_path, capsys, change, message: str
) -> None:
    from fisheye.shared.zarr.detect_training_box_source import (
        NamedRefinedRunError,
        admit_named_refined_detect_run,
    )
    from fisheye.shared.zarr.training_dataset_composition import TrainingDatasetCompositionError
    from fisheye.utils import export_detect_training_zarr as export
    from tests.unit.fisheye import test_prepare_detect_training_named_run as named_fx

    store = _accepted(chain_store, capsys)
    manifest_path = named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN, out="before")
    assert _crop_gate(store).refined_run_id == NEW_RUN

    change(store)

    # The named-run admission (the preflight reports it as a ValueError).
    with pytest.raises(ValueError, match=message):
        named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN, out="after")
    with pytest.raises(NamedRefinedRunError, match=message):
        admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store)
    assert not (tmp_path / "after").exists()
    # The export's re-admission of the manifest made before the change.
    for extra in ((), ("--dry-run",)):
        with pytest.raises(NamedRefinedRunError, match=message):
            export.main([
                "--manifest", str(manifest_path), "--merge",
                "--out-dir", str(tmp_path / "export"), *extra,
            ])
    assert not (tmp_path / "export").exists()
    # The crop gate's validator.
    with pytest.raises(TrainingDatasetCompositionError, match=message):
        _crop_gate(store)


def _eye_marked_absent_on_one_row(store: Path) -> None:
    _mark_absent(store, "eye_left", 1)


def _eye_mark_cleared(store: Path) -> None:
    # A writer that rewrites the row and says nothing of a mark clears it.
    assert seed_validity.write_marked_absent(
        _mask_group(store), component_name="eye_left", rows=[1]
    ) is True


def _every_row_kept_by_target_valid(store: Path) -> None:
    _add_target_valid(store, np.ones((3, len(mask_fx.SEED_LABELS)), dtype=bool))


# (marked before seeding, the change after acceptance, the name recorded, the name afterwards)
STILL_HOLDS_AFTER_ACCEPTANCE = [
    (False, _eye_marked_absent_on_one_row, seed_validity.EXPORT_RULE, seed_validity.MARKED_ABSENT_RULE),
    (True, _eye_mark_cleared, seed_validity.MARKED_ABSENT_RULE, seed_validity.EXPORT_RULE),
    (False, _every_row_kept_by_target_valid, seed_validity.EXPORT_RULE,
     f"{seed_validity.EXPORT_RULE}+target_valid_channels"),
]


@pytest.mark.parametrize(
    ("marked_before", "change", "recorded", "afterwards"), STILL_HOLDS_AFTER_ACCEPTANCE,
    ids=[case[1].__name__.strip("_") for case in STILL_HOLDS_AFTER_ACCEPTANCE],
)
def test_a_change_to_the_mask_run_that_touches_no_recorded_row_leaves_the_acceptance_standing(
    chain_store, tmp_path, capsys, marked_before: bool, change, recorded: str, afterwards: str
) -> None:
    """An eye marked absent on one row after acceptance, or such a mark cleared.

    Ordinary mask editing. No swim-bladder row or pixel changes, so a box run
    accepted on the masks is still taken by the admission, by the export's
    re-admission and by the crop gate, and can be accepted again on the masks.
    Only the name of the run's row rule changed, and that is not compared.
    """

    from fisheye.shared.zarr.detect_training_box_source import (
        BOX_SOURCE_KEY,
        BOX_SOURCES_KEY,
        admit_named_refined_detect_run,
    )
    from tests.unit.fisheye import test_prepare_detect_training_named_run as named_fx

    store = _mask_store(chain_store, empty=[(1, "eye_left")], approve=False)
    if marked_before:
        _mark_absent(store, "eye_left", 1)
    mask_fx.approve_all(store)
    _seed(store, apply=True)
    code, out = _accept(store, capsys)
    assert code == 0, out
    assert _record(store)["mask_row_validity_rule"] == recorded
    manifest_path = named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN, out="before")
    record_before = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    swim_before = np.asarray(_mask_group(store)["masks_roi"][:, SWIM]).copy()

    change(store)

    # The rule of the run has another name now; the swim bladder is as it was.
    source = mask_centroid_anchor.read_mask_anchors(
        _open(store), mask_run=MASK_RUN, component="swim_bladder"
    )
    assert source["validity_rule"] == afterwards != recorded
    assert np.array_equal(np.asarray(_mask_group(store)["masks_roi"][:, SWIM]), swim_before)
    # The record keeps the name it was written with.
    assert _record(store)["mask_row_validity_rule"] == recorded

    # The named-run admission gives the record it gave before.
    assert admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store) == record_before
    assert record_before["box_rule"]["mask_row_validity_rule"] == recorded
    after_path = named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN, out="after")
    assert json.loads(after_path.read_text())["datasets"][0][BOX_SOURCE_KEY] == record_before
    # The export's re-admission of the manifest made before the change.
    merged = named_fx._export(tmp_path, manifest_path)
    exported = merged.attrs["training_export"][BOX_SOURCES_KEY]["sources"][0]
    assert exported["refined_run"] == NEW_RUN
    assert exported["box_rule"]["mask_row_validity_rule"] == recorded
    # The crop gate's validator.
    assert _crop_gate(store).refined_run_id == NEW_RUN
    # And it can be accepted again on the masks; the acceptance records both names.
    code, out = _accept(store, capsys)
    assert code == 0, out
    evidence = _status(store)["review_basis_evidence"]
    assert evidence["mask_row_validity_rule_when_seeded"] == recorded
    assert evidence["mask_row_validity_rule"] == afterwards


def test_a_mask_basis_run_with_its_basis_removed_from_the_status_is_not_an_ordinary_candidate(
    chain_store, tmp_path, capsys
) -> None:
    from fisheye.shared.zarr.detect_training_box_source import (
        NamedRefinedRunError,
        admit_named_refined_detect_run,
    )
    from fisheye.shared.zarr.training_dataset_composition import TrainingDatasetCompositionError
    from tests.unit.fisheye import test_prepare_detect_training_named_run as named_fx

    store = _accepted(chain_store, capsys)
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    status = dict(run.attrs["detect_review_status"])
    for key in ("review_basis", "review_basis_evidence"):
        status.pop(key)
    run.attrs["detect_review_status"] = status

    with pytest.raises(ValueError, match="box binding was made for another review"):
        named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN)
    assert not (tmp_path / "set").exists()
    with pytest.raises(TrainingDatasetCompositionError, match="made for another review"):
        _crop_gate(store)

    # And with the binding removed as well: the status still says the
    # approval was made with a binding, so the run is one whose binding was
    # removed, to the admission and to the crop gate.
    del run.attrs[BOX_BINDING_ATTR]
    removed = "records that the approval was made with a box binding"
    with pytest.raises(ValueError, match=removed):
        named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN)
    with pytest.raises(NamedRefinedRunError, match=removed):
        admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store)
    with pytest.raises(TrainingDatasetCompositionError, match=removed):
        _crop_gate(store)

    # With that field removed from the status too, it reads as a session
    # approval made before bindings existed, which says nothing of which
    # boxes it is of.
    status.pop(BOX_BINDING_STATUS_KEY)
    run.attrs["detect_review_status"] = status
    with pytest.raises(ValueError, match="carries no box binding"):
        named_fx._prepare(tmp_path, [store], "--refined-run", NEW_RUN)
    with pytest.raises(NamedRefinedRunError, match="carries no box binding"):
        admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store)


def test_an_acceptance_on_the_masks_says_it_was_made_with_a_box_binding(
    chain_store, capsys
) -> None:
    from fisheye.shared.zarr.detect_training_box_source import (
        NamedRefinedRunError,
        admit_named_refined_detect_run,
    )
    from fisheye.shared.zarr.training_dataset_composition import TrainingDatasetCompositionError

    store = _accepted(chain_store, capsys)
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    status = run.attrs["detect_review_status"]
    binding = run.attrs[BOX_BINDING_ATTR]
    assert status["review_basis"] == REVIEW_BASIS_DERIVED_FROM_MASKS
    assert status[BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION == binding["schema_version"]
    assert binding["bound_by"] == "acceptance"
    assert binding["boxes"] == status["review_basis_evidence"]["boxes_at_acceptance"]
    _crop_gate(store)

    # The masks, their review and the boxes are as accepted, so the basis
    # holds; without the binding the run is refused all the same.
    del run.attrs[BOX_BINDING_ATTR]
    removed = "records that the approval was made with a box binding"
    with pytest.raises(TrainingDatasetCompositionError, match=removed):
        _crop_gate(store)
    with pytest.raises(NamedRefinedRunError, match=removed):
        admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store)


# --------------------------------------------------------------------------
# accepting on a store that already has crops

def test_accepting_on_the_masks_leaves_the_root_file_and_the_crop_run_as_they_were(
    tmp_path, monkeypatch, no_registry, capsys
) -> None:
    """The November stores: reviewed boxes, crops cut from them, then masks.

    The root file carries the consolidated metadata the published crop run is
    read through. Accepting a second box run must not rewrite it.
    """

    from fisheye.flow import probes
    from fisheye.shared.zarr.training_crop_materialization import (
        bind_training_crop_materialization,
    )
    from fisheye.training.training_crop_materialization_publication import (
        add_sampled_images_full_crops_to_training_store,
    )

    store, spec_path = chain_fx._store_with_detector_run(tmp_path, monkeypatch)
    values = chain_fx._values(store, spec_path)
    # The base's publication mark is on the root before anything is cut from it.
    _open(store, "r+").attrs["sampled_training_base_publication"] = {"publication_status": "complete"}
    chain_fx._seed_review(store)
    chain_fx._review_and_accept(store, monkeypatch)
    gate = probes.detection_review_approved(values)
    add_sampled_images_full_crops_to_training_store(
        training_zarr=store, run_id=chain_fx.CROP_RUN, refined_run_id=chain_fx.REFINED_RUN,
        scratch_root=chain_fx._scratch("job"), roi_size_wh=(mask_fx.ROI, mask_fx.ROI),
    )
    # Masks seeded on the crops, reviewed, and boxes placed on their centres.
    valid = mask_fx.write_seed_run(store, chain_fx.CROP_RUN)
    mask_fx.write_editable_run(store, valid)
    for row, rect in enumerate(SWIM_RECTS):
        _draw_swim(store, row, rect)
    mask_fx.approve_all(store)
    _seed(store, apply=True)

    def crop_binding() -> dict:
        return dict(bind_training_crop_materialization(store, run_id=chain_fx.CROP_RUN).binding)

    root_file, binding = (store / "zarr.json").read_bytes(), crop_binding()
    crop_probe = probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    assert json.loads(root_file)["consolidated_metadata"]
    assert _open(store).attrs["training_artifact_status"] == "review_complete"

    code, out = _accept(store, capsys)

    assert code == 0, out
    status = _status(store)
    assert status["state"] == "approved" and status["review_basis"] == REVIEW_BASIS_DERIVED_FROM_MASKS
    assert f"detect_frame_decision_runs/{NEW_RUN}" in _open(store)
    # The root file, the crop run's binding, the first review's gate and the
    # crop probe's result are exactly what they were.
    assert (store / "zarr.json").read_bytes() == root_file
    assert crop_binding() == binding
    assert probes.detection_review_approved(values) == gate
    assert probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate}) == crop_probe
