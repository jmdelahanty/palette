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
from fisheye.shared.mask_geometry import mask_pixel_centroid
from fisheye.training import mask_centroid_anchor
from fisheye.training.mask_derivation_currency import (
    ROW_PIXEL_DIGEST_RULE,
    mask_run_row_pixel_digests,
)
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
    digests = mask_run_row_pixel_digests(
        mask["masks_roi"], mask_fx.SEED_LABELS, ("swim_bladder",), [0, 1, 2]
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

    # The shared reader accepts nothing on the mask basis: it cannot see the pixels.
    run = _open(store)["refined_detect_runs"][NEW_RUN]
    with pytest.raises(ReviewBasisError, match="mask_anchor_basis_evidence"):
        review_basis_evidence(run, REVIEW_BASIS_DERIVED_FROM_MASKS, root=_open(store))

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
