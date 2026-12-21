"""Eye-assignment method selection through the real subject-mask finalizer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.refinement import finalize_subject_masks as mod
from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
    eye_assignment_method_parameters,
)
from fisheye.shared.detect_reason_codec import read_reason_labels
from tests.unit.fisheye import numeric_golden
from tests.unit.fisheye.test_finalize_subject_masks import (
    _build_probability_root,
    _patch_refined_subject_provenance,
)

# Captured from origin/main 16ff4433e (before eye_assignment_method existed)
# by finalizing ``_build_probability_root()`` with chunk_size=1.
DEFAULT_GOLDEN = {
    "science": "ec58ca8a30e11b86187b94cb93c5b4d86ac062210b3de9b29b7cfa84c75da5c0",
    "arrays": "f8be7533bc194456e20c85871ea581fa86cb741ac04bea9ab80b27fa9298b9e8",
    "summary": "e02705b05b9f4a0a1f24655451b8fab6a01859f1845e0ec47893777e252ee034",
}


def _arrays(group: zarr.Group) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def walk(node: zarr.Group, prefix: str) -> None:
        for name in sorted(node.array_keys()):
            out[f"{prefix}{name}"] = np.asarray(node[name][:])
        for name in sorted(node.group_keys()):
            walk(node[name], f"{prefix}{name}/")

    walk(group, "")
    return out


def _arrays_digest(group: "zarr.Group | dict[str, np.ndarray]") -> str:
    """Raw-bytes digest: exact on one machine, NOT comparable across machines."""

    arrays = group if isinstance(group, dict) else _arrays(group)
    hasher = hashlib.sha256()
    for path, data in arrays.items():
        hasher.update(f"{path}|{data.dtype}|{data.shape}".encode())
        hasher.update(np.ascontiguousarray(data).tobytes())
    return hasher.hexdigest()


def _fingerprint(
    run: zarr.Group, arrays: "dict[str, np.ndarray] | None" = None
) -> dict[str, str]:
    return {
        "science": run.attrs[mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR]["digest"],
        "arrays": _arrays_digest(run if arrays is None else arrays),
        "summary": hashlib.sha256(
            json.dumps(dict(run.attrs["eyes_union_assignment_summary"]), sort_keys=True).encode()
        ).hexdigest(),
    }


def _eye_source_payloads(run: zarr.Group) -> dict[str, dict]:
    identity = run.attrs[mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR]
    sources = identity["payload"]["inference_contract"]["component_sources_and_policies"]
    return {name: dict(sources[name]) for name in ("eye_left", "eye_right")}


@pytest.mark.parametrize("explicit", [False, True])
def test_default_eye_assignment_is_byte_identical_to_main(monkeypatch, explicit: bool) -> None:
    _patch_refined_subject_provenance(monkeypatch)
    root = _build_probability_root()
    kwargs = {"eye_assignment_method": EYES_UNION_ASSIGNMENT_METHOD} if explicit else {}
    summary = mod.finalize_subject_mask_run(
        root, subject_run="subject_probs_001", refined_run="r", chunk_size=1, **kwargs
    )
    run = root["refined_subject_masks_runs/r"]
    arrays = _arrays(run)
    golden = numeric_golden.load_or_write("finalize_default_assignment_main_16ff4433e", arrays)
    # Provenance (exact): stored arrays + live identity/summary reproduce main.
    assert _fingerprint(run, numeric_golden.substitute(arrays, golden)) == DEFAULT_GOLDEN
    # Preservation: masks/ints/bools exact; float metrics within tolerance.
    numeric_golden.assert_matches(arrays, golden)
    assert "eye_assignment_method" not in summary
    for payload in _eye_source_payloads(run).values():
        assert payload["assignment_method"] == EYES_UNION_ASSIGNMENT_METHOD
        assert "assignment_parameters" not in payload


def _component_run(root: zarr.Group, name: str, **kwargs) -> zarr.Group:
    mod.finalize_subject_mask_run(
        root,
        subject_run="subject_probs_001",
        refined_run=name,
        chunk_size=1,
        eye_assignment_method=EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        **kwargs,
    )
    return root[f"refined_subject_masks_runs/{name}"]


def test_component_eye_assignment_is_selected_recorded_and_persisted(monkeypatch) -> None:
    _patch_refined_subject_provenance(monkeypatch)
    root = _build_probability_root()
    run = _component_run(root, "component")

    # Recorded in the scientific identity, the run attrs and provenance.
    expected_parameters = eye_assignment_method_parameters(
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    for payload in _eye_source_payloads(run).values():
        assert payload["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
        assert payload["assignment_parameters"] == expected_parameters
    summary = dict(run.attrs["eyes_union_assignment_summary"])
    assert summary["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    assert summary["assignment_parameters"] == expected_parameters
    assert summary["split_mode_rows"] == {"eye_components": 2, "body_midline": 0}
    assert summary["swim_bladder_masks_supplied"] is True
    assert summary["swim_bladder_keypoint_index"] == 0
    assert summary["label_geometry_disagree_rows"] == 0
    provenance_summary = run.attrs["provenance"]["inputs"]["eyes_union_assignment_summary"]
    assert provenance_summary["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    assert (
        run.attrs[mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR]["digest"]
        != DEFAULT_GOLDEN["science"]
    )

    # Per-row split-mode tags are persisted in the canonical reason column.
    for component in ("eye_left", "eye_right"):
        labels = read_reason_labels(run["components"][component])
        assert labels is not None
        for label in np.asarray(labels).tolist():
            tags = str(label).split("|")
            assert "split_by_eye_components" in tags
            assert "split_by_keypoint" not in tags

    # The two 3x3 eye blobs are kept whole.
    masks = np.asarray(run["masks_roi"][:])
    names = ["subject_body", "eye_left", "eye_right", "swim_bladder"]
    left = masks[:, names.index("eye_left")]
    right = masks[:, names.index("eye_right")]
    assert left[0, 1:4, 1:4].all() and int(left[0].sum()) == 9
    assert right[0, 1:4, 6:9].all() and int(right[0].sum()) == 9
    assert left[1, 3:6, 1:4].all() and right[1, 3:6, 6:9].all()


def test_component_eye_assignment_without_swim_bladder_uses_keypoint_axis(monkeypatch) -> None:
    _patch_refined_subject_provenance(monkeypatch)
    root = _build_probability_root()
    probs = np.asarray(root["subject_mask_runs/subject_probs_001/mask_probs_roi"][:])
    probs[:, 1] = 0
    probs[:, 1, 2:5, 2:8] = 255  # one merged eye blob per row
    root["subject_mask_runs/subject_probs_001/mask_probs_roi"][:] = probs

    with_bladder = _component_run(root, "merged_with_bladder")
    no_bladder = _component_run(
        root, "merged_no_bladder", components=["subject_body", "eye_left", "eye_right"]
    )

    with_tags = str(read_reason_labels(with_bladder["components"]["eye_left"])[0]).split("|")
    assert "split_by_body_midline" in with_tags
    assert "midline_axis_swim_bladder_mask" in with_tags
    summary = dict(no_bladder.attrs["eyes_union_assignment_summary"])
    assert summary["swim_bladder_masks_supplied"] is False
    assert summary["midline_axis_source_rows"]["midline_axis_keypoint_heading"] == 2
    no_tags = str(read_reason_labels(no_bladder["components"]["eye_left"])[0]).split("|")
    assert "midline_axis_keypoint_heading" in no_tags
    # The swim-bladder keypoint label resolved, so no fallback is recorded.
    assert summary["swim_bladder_keypoint_index"] is not None
    assert summary["swim_bladder_keypoint_unavailable_reason"] is None
    assert summary["small_component_kept_whole_rows"] == 0
    assert summary["ambiguous_component_naming_rows"] == 0


class _FakeKeypointGroup:
    def __init__(self, labels, *, source_bindings=None, keypoints=True):
        self._labels = labels
        self.attrs = {"keypoint_labels": list(labels)}
        if source_bindings is not None:
            self.attrs["source_bindings"] = source_bindings
        self._keypoints = (
            np.zeros((2, len(labels), 2), dtype=np.float32) if keypoints else None
        )

    def get(self, name):
        return self._keypoints if name == "keypoints_roi" else None


def test_swim_bladder_keypoint_fallback_is_narrow_and_recorded() -> None:
    resolve = mod._resolve_optional_swim_bladder_keypoint_index
    labels = ["swim_bladder", "eye_left", "eye_right"]
    assert resolve(_FakeKeypointGroup(labels), "kp") == (0, None)
    assert resolve(None, "kp") == (None, "assignment_keypoint_run_unavailable")
    assert resolve(_FakeKeypointGroup(labels, keypoints=False), "kp") == (
        None,
        "keypoints_roi_unavailable",
    )
    assert resolve(_FakeKeypointGroup(["eye_left", "eye_right"]), "kp") == (
        None,
        "swim_bladder_keypoint_label_absent",
    )
    # A malformed digest-bound source binding or a label/count mismatch is an
    # error, not a silent fallback (previously ``except Exception``).
    with pytest.raises((TypeError, KeyError, ValueError)):
        resolve(_FakeKeypointGroup(labels, source_bindings={"not": "a manifest"}), "kp")
    mismatched = _FakeKeypointGroup(labels)
    mismatched._keypoints = np.zeros((2, 5, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="does not match"):
        resolve(mismatched, "kp")


def test_component_eye_assignment_process_shards_match_serial(monkeypatch, tmp_path: Path) -> None:
    _patch_refined_subject_provenance(monkeypatch)
    zarr_path = tmp_path / "analysis.zarr"
    _build_probability_root(zarr_path)
    for name, backend in (("shards", "process_shards"), ("serial", "serial_driver")):
        mod.finalize_subject_masks(
            zarr_path,
            subject_run="subject_probs_001",
            refined_run=name,
            chunk_size=1,
            execution_backend=backend,
            num_workers=2 if backend == "process_shards" else None,
            eye_assignment_method=EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
            defer_registry_status=True,
        )
    root = zarr.open_group(str(zarr_path), mode="r")
    shards = root["refined_subject_masks_runs/shards"]
    serial = root["refined_subject_masks_runs/serial"]
    assert (
        shards.attrs[mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR]["digest"]
        == serial.attrs[mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR]["digest"]
    )
    assert dict(shards.attrs["eyes_union_assignment_summary"])["assignment_method"] == (
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    np.testing.assert_array_equal(shards["masks_roi"][:], serial["masks_roi"][:])


def test_eye_assignment_method_is_validated(monkeypatch) -> None:
    _patch_refined_subject_provenance(monkeypatch)
    root = _build_probability_root()
    with pytest.raises(ValueError, match="eye_assignment_method must be one of"):
        mod.finalize_subject_mask_run(
            root, subject_run="subject_probs_001", refined_run="bad", eye_assignment_method="x"
        )
    with pytest.raises(ValueError, match="requires both eye components"):
        mod.finalize_subject_mask_run(
            root,
            subject_run="subject_probs_001",
            refined_run="bad",
            components=["subject_body", "swim_bladder"],
            eye_assignment_method=EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        )
    defaults = mod._build_parser().parse_args(["/tmp/analysis.zarr"])
    assert defaults.eye_assignment_method == EYES_UNION_ASSIGNMENT_METHOD
    selected = mod._build_parser().parse_args(
        [
            "/tmp/analysis.zarr",
            "--eye-assignment-method",
            EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        ]
    )
    assert selected.eye_assignment_method == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    with pytest.raises(SystemExit):
        mod._build_parser().parse_args(
            ["/tmp/analysis.zarr", "--eye-assignment-method", "x"]
        )


def test_component_eye_assignment_passes_strict_canonical_publication(
    tmp_path: Path, monkeypatch
) -> None:
    """The canonical (closed-world) refined publication accepts the new method."""

    from fisheye.shared.proof_verification import proof_verification_scope
    from fisheye.shared.refined_subject_mask_coordinate_publication import (
        _load_completed_ineligible_refined_subject_mask_coordinate_surfaces,
    )
    from tests.unit.fisheye.test_finalize_subject_masks import _clone_finalizer_template
    from tests.unit.fisheye.subject_mask_finalizer_test_fixtures import (
        resolve_subject_mask_finalizer_archive_template,
    )

    root = _clone_finalizer_template(
        tmp_path, resolve_subject_mask_finalizer_archive_template(mismatched=False)
    )
    for name in ("get_git_info",):
        monkeypatch.setattr(
            mod,
            name,
            lambda repo_path=None: {  # noqa: ARG005
                "commit_hash": "c" * 40,
                "short_hash": "cccccccc",
                "branch": "main",
                "is_dirty": False,
                "remote_url": "git@example.com:palette.git",
            },
        )
    summary = mod.finalize_subject_mask_run(
        root,
        subject_run="s1",
        refined_run="r_component",
        chunk_size=2,
        write_eye_geometry=False,
        write_component_contours=False,
        write_sampled_component_contours=False,
        eye_assignment_method=EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
    )
    assert summary["canonical_coordinate_publication"] is True
    run = root["refined_subject_masks_runs/r_component"]
    assert dict(run.attrs["eyes_union_assignment_summary"])["assignment_method"] == (
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    with proof_verification_scope():
        pending = _load_completed_ineligible_refined_subject_mask_coordinate_surfaces(
            root,
            "refined_subject_masks_runs/r_component",
            expected_publication_owner=run.attrs[
                mod.REFINED_SUBJECT_MASK_PUBLICATION_OWNER_ATTR
            ],
        )
    assert pending is not None


def test_component_eye_assignment_published_layout_process_shards_match_serial(
    monkeypatch, tmp_path: Path
) -> None:
    """Shard-band workers of the published layout select and record the method.

    Each process-shard worker owns whole ``masks_roi`` shard bands and starts
    as a fresh interpreter; every one must split eyes with the component method
    the run records, exactly like the serial driver.
    """

    from fisheye.shared.subject_mask_chunks import (
        REFINED_MASKS_LAYOUT_EXPLICIT,
        REFINED_MASKS_LAYOUT_PUBLISHED,
    )
    from tests.unit.fisheye.test_refined_subject_mask_published_layout import (
        _SMALL_SHARD_ROWS,
        _build_root,
        _patch_provenance,
        _small_shard_layout,
    )

    _patch_provenance(monkeypatch)
    _small_shard_layout(monkeypatch)
    n_rows = 37  # two whole shard bands plus a partial one
    zarr_path = tmp_path / "published.zarr"
    root = _build_root(zarr_path, n_rows)
    probs = np.asarray(root["subject_mask_runs/subject_probs_001/mask_probs_roi"][:])
    probs[7, 1] = 0
    probs[7, 1, 2:5, 2:8] = 255  # one merged blob: split along the body midline
    probs[23, 1] = 0
    probs[23, 1, 2:5, 2:8] = 255
    root["subject_mask_runs/subject_probs_001/mask_probs_roi"][:] = probs

    runs = {}
    for name, backend, layout in (
        ("published_shards", "process_shards", REFINED_MASKS_LAYOUT_PUBLISHED),
        ("serial", "serial_driver", REFINED_MASKS_LAYOUT_EXPLICIT),
    ):
        mod.finalize_subject_mask_run(
            root,
            zarr_path=zarr_path,
            subject_run="subject_probs_001",
            refined_run=name,
            components=("subject_body", "eye_left", "eye_right", "swim_bladder"),
            chunk_size=5,
            write_component_contours=False,
            write_sampled_component_contours=False,
            execution_backend=backend,
            num_workers=3 if backend == "process_shards" else None,
            dense_mask_layout=layout,
            eye_assignment_method=EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        )
        runs[name] = root[f"refined_subject_masks_runs/{name}"]
    published = runs["published_shards"]
    serial = runs["serial"]

    # The published run really used several shard-band workers.
    partition = published.attrs["dense_mask_worker_partition"]
    assert partition["band_rows"] == _SMALL_SHARD_ROWS
    assert len(partition["worker_row_ranges"]) > 1

    np.testing.assert_array_equal(published["masks_roi"][:], serial["masks_roi"][:])
    published_summary = dict(published.attrs["eyes_union_assignment_summary"])
    assert published_summary == dict(serial.attrs["eyes_union_assignment_summary"])
    assert published_summary["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    assert published_summary["split_mode_rows"]["body_midline"] == 2
    assert (
        published.attrs["provenance"]["inputs"]["eyes_union_assignment_summary"][
            "assignment_method"
        ]
        == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    attr = mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR
    assert published.attrs[attr]["digest"] == serial.attrs[attr]["digest"]
    expected_parameters = eye_assignment_method_parameters(
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    for payload in _eye_source_payloads(published).values():
        assert payload["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
        assert payload["assignment_parameters"] == expected_parameters
    receipt = json.loads(
        (
            zarr_path
            / "refined_subject_masks_runs"
            / "published_shards"
            / mod.REFINED_SUBJECT_MASK_WORKER_SEMANTIC_RECEIPT_SIDECAR
        ).read_text()
    )
    assert receipt["payload"]["scientific_identity_digest"] == published.attrs[attr][
        "digest"
    ]

    for component in ("eye_left", "eye_right"):
        published_labels = [
            str(label) for label in read_reason_labels(published["components"][component])
        ]
        serial_labels = [
            str(label) for label in read_reason_labels(serial["components"][component])
        ]
        assert published_labels == serial_labels
        for row, label in enumerate(published_labels):
            tags = label.split("|")
            # No worker fell back to the keypoint-distance split.
            assert "split_by_keypoint" not in tags, (component, row, tags)
            if row in (7, 23):
                assert "split_by_body_midline" in tags, (component, row, tags)
            elif row % 5:
                assert "split_by_eye_components" in tags, (component, row, tags)
