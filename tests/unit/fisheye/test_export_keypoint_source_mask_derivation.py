"""The source check of a merged keypoint export runs the mask-derivation check again.

The legacy kind of the merged keypoint export refuses a mask-derived label
version whose masks were corrected (``fisheye.training.mask_derivation_currency``).
It records the status of that check, the run it ran on, and the attributes of
that run the check resolved on. ``check_training_export_source_digests`` runs
the same check again on the source as it is now.

Real exporter and real check command throughout. The mask-derived version is
built by the repo's own generator (``native_mask_tail_review``), approved in
the editor, and its masks are edited in its editable mask run, as in
``test_mask_derivation_currency.py``.

Two things are added to the generated store so that the legacy merged path
exports it (``_version_store``); neither is read by the mask-derivation check:

- ``bbox_norm_coords`` on the generated crop run (a copy of its
  ``source_bbox_norm_coords``), which the legacy path requires;
- a refined run, named in the manifest, that the row gate switches the labels
  to. The legacy path reads the label run's skeleton through
  ``_keypoint_schema_attrs``, which refuses a native version's own
  ``source_bindings``, so the version's own labels cannot be exported by it.
  The check runs on the run resolved before the row gate, which is the
  version.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.recovered_training_review_contract import NATIVE_REVIEW_SCHEMA
from fisheye.training.mask_derivation_currency import (
    OutdatedMaskDerivationError,
    mask_derivation_row_digests,
    reapprove_mask_derived_rows,
)
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_keypoint_source_digests as ksd
from tests.unit.fisheye.test_check_training_export_source_digests import _tree_digest
from tests.unit.fisheye.test_export_keypoint_source_run_digests import (  # noqa: F401
    EXTERNAL,
    RAW,
    _export,
    _record,
    _report,
    _separate_manifest,
    raw,
    separate,
)
from tests.unit.fisheye.test_export_keypoint_training_zarr import _manifest_for_single_source
from tests.unit.fisheye.test_mask_derivation_currency import (  # noqa: F401
    BODY,
    LEFT,
    SWIM,
    _edit,
    _manifest,
    _root,
    keypoint_version,
    scratch,
)

HAND_REFINED = "refined_keypoints_runs/hand_refined"
VERSION_ATTRS = ["schema_id", "source_bindings", "source_subject_mask_run"]


def _source(export: Path) -> dict:
    (source,) = _report(export)["sources"]
    return source


def _gate_attributes(export: Path, run: str) -> list[tuple]:
    (source,) = _record(export)["sources"]
    return [
        (entry["name"], entry["present"], entry.get("store"))
        for entry in source["labels"]["attributes"]
        if entry["path"] == run and entry["name"] in VERSION_ATTRS
    ]


def _as_written_before_the_attributes(export: Path) -> None:
    """Rewrite the export's record as the exporter wrote it before it recorded the check's attributes.

    That exporter wrote ``mask_derivation_status`` and
    ``mask_derivation_checked_run`` only. ``source_bindings`` stays where the
    checked run is also the label run: it was recorded for the label run already.
    """

    root = _root(export, "a")
    training_export = dict(root.attrs["training_export"])
    record = training_export[sd.SOURCE_RUN_DIGESTS_KEY]
    for source in record["sources"]:
        run = source["mask_derivation_checked_run"]
        label_run = source["label_runs"][0]["path"]
        source.pop("mask_derivation_checked_run_store", None)
        source["labels"]["attributes"] = [
            entry for entry in source["labels"]["attributes"]
            if not (entry["path"] == run and entry["name"] in VERSION_ATTRS
                    and not (run == label_run and entry["name"] == "source_bindings"))
        ]
    sd.validate_source_run_digests(record)
    root.attrs["training_export"] = training_export


# --- a run that is not mask-derived ---------------------------------------------


def test_a_run_that_is_not_mask_derived_records_the_schema_it_was_judged_by(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (recorded,) = _record(export)["sources"]
    assert recorded["mask_derivation_status"] == "not_applicable"
    assert recorded["mask_derivation_checked_run"] == RAW
    assert "mask_derivation_checked_run_store" not in recorded
    # The check read the schema and nothing else; source_bindings is there for the label run.
    assert ksd.mask_derivation_attribute_names("not_applicable") == ("schema_id",)
    assert _gate_attributes(export, RAW) == [("schema_id", False, None), ("source_bindings", False, None)]
    source = _source(export)
    assert source["status"] == "unchanged"
    assert source["labels"]["mask_derivation_differences"] == []
    assert source["mask_derivation"] == {
        "checked_run": RAW, "status_recorded": "not_applicable", "status_now": "not_applicable",
        "attributes_recorded": True, "now": source["mask_derivation"]["now"],
    }
    assert source["mask_derivation"]["now"]["reason"] == "not a mask-derived tail version"


def test_a_schema_set_after_the_export_is_labels_changed_and_a_re_export_refuses(
    tmp_path: Path, raw: Path, capsys
) -> None:
    """The reviewer's case: the checked run becomes a mask-derived version after the export."""

    manifest = _manifest_for_single_source(raw)
    export = _export(tmp_path, manifest)
    assert check.main(["--export", str(export)]) == 0
    _root(raw, "a")[RAW].attrs["schema_id"] = NATIVE_REVIEW_SCHEMA
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == 1
    text = capsys.readouterr().out
    assert "labels_changed" in text and "a re-export would refuse" in text
    source = _source(export)
    assert source["status"] == "labels_changed"
    labels = source["labels"]
    # The two kinds are kept apart: the attribute that differs, and what the check says now.
    assert labels["attribute_differences"] == [f'{RAW} schema_id was absent, is "{NATIVE_REVIEW_SCHEMA}"']
    (difference,) = labels["mask_derivation_differences"]
    assert difference.startswith(
        f"{RAW}: the mask-derivation check said not_applicable at export and says unverifiable now; "
        "a re-export would refuse: "
    )
    assert "the version has no source binding" in difference
    assert labels["array_differences"] == [] and labels["absent_now_present"] == []
    assert labels["differences"] == [*labels["attribute_differences"], difference]
    assert labels["sha256_now"] == labels["sha256_recorded"]
    assert source["mask_derivation"]["status_now"] == "unverifiable"
    assert source["images"]["changed"] is False
    with pytest.raises(OutdatedMaskDerivationError, match="the version has no source binding"):
        _export(tmp_path, manifest, name="again.zarr")


def test_a_checked_run_in_the_annotation_store_is_checked_there(tmp_path: Path, separate) -> None:
    source_store, annotation = separate
    # The manifest-named annotation is taken from the annotation store while the source store has
    # no such keypoint run; the legacy path wants its arrays at the same path in the source store.
    _root(source_store, "a").create_group("refined_keypoints_runs")
    shutil.copytree(annotation / EXTERNAL, source_store / EXTERNAL)
    manifest = _separate_manifest(source_store, annotation)
    manifest["datasets"][0].update(
        keypoint_run="kp_not_there", annotation_source_parent="refined_keypoints_runs",
        keypoints_array_path=f"{EXTERNAL}/keypoints_roi", detection_success_path=f"{EXTERNAL}/usable_keypoints",
    )
    export = _export(tmp_path, manifest)
    (recorded,) = _record(export)["sources"]
    assert recorded["mask_derivation_checked_run"] == EXTERNAL
    assert recorded["mask_derivation_checked_run_store"] == "annotation"
    assert ("schema_id", False, "annotation") in _gate_attributes(export, EXTERNAL)
    source = _source(export)
    assert source["status"] == "unchanged"
    assert source["mask_derivation"]["store"] == "annotation"
    # The run of the same path in the source store is not the run that was checked.
    _root(source_store, "a")[EXTERNAL].attrs["schema_id"] = NATIVE_REVIEW_SCHEMA
    assert _source(export)["labels"]["mask_derivation_differences"] == []
    _root(annotation, "a")[EXTERNAL].attrs["schema_id"] = NATIVE_REVIEW_SCHEMA
    source = _source(export)
    assert source["status"] == "labels_changed"
    assert source["labels"]["mask_derivation_differences"][0].startswith(
        f"{EXTERNAL} (annotation store): the mask-derivation check said not_applicable at export "
        "and says unverifiable now; a re-export would refuse: "
    )


# --- a mask-derived version built by the generator -----------------------------


def _version_store(keypoint_version) -> tuple[Path, dict, str, dict]:
    """The generated store, completed for the legacy merged path (see the module); returns its manifest too."""

    path, result, run = keypoint_version
    root = _root(path, "a")
    version = root[f"refined_keypoints_runs/{run}"]
    crop = root[result["paths"]["crop"]]
    crop.create_array("bbox_norm_coords", data=np.asarray(crop["source_bbox_norm_coords"][:]))
    refined = root.create_group(HAND_REFINED)
    refined.attrs.update({
        "source_keypoints_run": "kp_not_there", "skeleton_id": version.attrs["skeleton_id"],
        "kpt_shape": [19, 2], "keypoint_labels": list(version.attrs["keypoint_labels"]),
    })
    refined.create_array("keypoints_roi", data=np.asarray(version["keypoints_roi"][:]))
    refined.create_array("usable_keypoints", data=np.ones(3, dtype=bool))
    manifest = _manifest(path, keypoint_run="kp_not_there", annotation_run=run)
    manifest["datasets"][0]["refined_keypoint_run"] = "hand_refined"
    return path, result, run, manifest


@pytest.fixture
def exported(tmp_path: Path, keypoint_version) -> tuple[Path, Path, dict, str, dict]:
    """``(export, store, generator result, version run name, manifest)``, exported while current."""

    path, result, run, manifest = _version_store(keypoint_version)
    export = _export(tmp_path, manifest, row_gate_policy="auto")
    return export, path, result, run, manifest


def test_a_current_version_records_what_the_check_resolved_on(exported) -> None:
    export, path, result, run, _ = exported
    version = f"refined_keypoints_runs/{run}"
    (recorded,) = _record(export)["sources"]
    assert recorded["mask_derivation_status"] == "current"
    # The run resolved before the row gate; the labels were then taken from the refined run.
    assert recorded["mask_derivation_checked_run"] == version
    assert recorded["label_runs"][0]["path"] == HAND_REFINED
    assert version not in [reference["path"] for reference in recorded["label_runs"]]
    assert _gate_attributes(export, version) == [(name, True, None) for name in VERSION_ATTRS]
    stored = dict(_root(path)[version].attrs)
    for entry in recorded["labels"]["attributes"]:
        if entry["path"] == version:
            assert entry["value"] == json.loads(json.dumps(stored[entry["name"]]))
    source = _source(export)
    assert source["status"] == "unchanged"
    assert source["labels"]["mask_derivation_differences"] == [] and source["labels"]["notes"] == []
    now = source["mask_derivation"]["now"]
    assert (source["mask_derivation"]["status_recorded"], now["status"]) == ("current", "current")
    assert now["sealed_mask_run"] == result["paths"]["mask"]
    assert now["compared_runs"] == [result["paths"]["mask_edit"]]
    assert now["channels"] == ["subject_body", "swim_bladder"]


def test_a_derivation_mask_corrected_after_the_export_is_labels_changed_and_a_re_export_refuses(
    tmp_path: Path, exported, capsys
) -> None:
    export, path, result, run, manifest = exported
    version = f"refined_keypoints_runs/{run}"
    _edit(path, result, 1, BODY)
    before = _tree_digest(path, export)
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == 1
    text = capsys.readouterr().out
    # Read-only: nothing in the source store or the export was written.
    assert _tree_digest(path, export) == before
    assert "labels_changed" in text
    assert "a re-export would refuse" in text and "roi 1 (frame 11: subject_body)" in text
    source = _source(export)
    assert source["status"] == "labels_changed"
    labels = source["labels"]
    # No array, absent path or attribute the export read differs: the masks do.
    assert labels["array_differences"] == labels["absent_now_present"] == labels["attribute_differences"] == []
    assert labels["sha256_now"] == labels["sha256_recorded"]
    (difference,) = labels["mask_derivation_differences"]
    assert labels["differences"] == [difference]
    assert difference.startswith(
        f"{version}: the mask-derivation check said current at export and says outdated now; "
        f"a re-export would refuse: Refined keypoint run {run!r} is outdated"
    )
    assert f"Compared {result['paths']['mask']} with {result['paths']['mask_edit']}" in difference
    now = source["mask_derivation"]["now"]
    assert [(row["roi_idx"], row["frame_indices"], row["channels"]) for row in now["outdated_rows"]] == [
        (1, 11, ["subject_body"])]
    with pytest.raises(OutdatedMaskDerivationError, match=r"roi 1 \(frame 11: subject_body\)"):
        _export(tmp_path, manifest, name="again.zarr", row_gate_policy="auto")
    # The pixels put back: the version is current again and so is the check.
    _edit(path, result, 1, BODY)
    assert _source(export)["status"] == "unchanged"


def test_a_mask_the_labels_were_not_derived_from_is_unchanged(tmp_path: Path, exported) -> None:
    export, path, result, _, manifest = exported
    # A keypoint-sourced head derives its labels from the body and the swim bladder only.
    _edit(path, result, 1, LEFT)
    source = _source(export)
    assert source["status"] == "unchanged"
    assert source["labels"]["mask_derivation_differences"] == [] and source["labels"]["notes"] == []
    _export(tmp_path, manifest, name="again.zarr", row_gate_policy="auto")


def test_a_re_approved_version_is_unchanged_with_the_rows_said(tmp_path: Path, exported, capsys) -> None:
    """A re-approval makes the version current again: a re-export passes and reads the same labels."""

    export, path, result, run, manifest = exported
    version = f"refined_keypoints_runs/{run}"
    _edit(path, result, 2, SWIM)
    assert _source(export)["status"] == "labels_changed"
    reapprove_mask_derived_rows(
        _root(path, "a"), run, reviewer="second-reviewer",
        served_digests=mask_derivation_row_digests(_root(path), run, [2]),
    )
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == 0
    assert "re-approval (roi 2 (swim_bladder))" in capsys.readouterr().out
    source = _source(export)
    assert source["status"] == "unchanged"
    assert source["labels"]["mask_derivation_differences"] == [] and source["labels"]["differences"] == []
    assert source["labels"]["notes"] == [
        f"{version}: 1 row(s) differ from the masks the labels were derived from and are accepted by a "
        "mask re-approval (roi 2 (swim_bladder)); a re-export would pass the check. Whether the masks "
        "were corrected before or after the export is not recorded"
    ]
    now = source["mask_derivation"]["now"]
    assert (now["status"], now["reapproved_row_count"], now["outdated_row_count"]) == ("current", 1, 0)
    again = _export(tmp_path, manifest, name="again.zarr", row_gate_policy="auto")
    assert _record(again)["sources"][0]["labels"]["sha256"] == _record(export)["sources"][0]["labels"]["sha256"]
    # A later correction of the re-approved row is outdated again.
    _edit(path, result, 2, BODY)
    source = _source(export)
    assert source["status"] == "labels_changed"
    assert "roi 2 (frame 23: subject_body" in source["labels"]["mask_derivation_differences"][0]


def test_a_version_that_names_other_sealed_masks_is_labels_changed_twice_over(exported) -> None:
    export, path, _, run, _ = exported
    version = f"refined_keypoints_runs/{run}"
    _root(path, "a")[version].attrs["source_subject_mask_run"] = "another_snapshot"
    labels = _source(export)["labels"]
    assert len(labels["attribute_differences"]) == 1
    assert labels["attribute_differences"][0].startswith(f"{version} source_subject_mask_run was ")
    assert "says unverifiable now" in labels["mask_derivation_differences"][0]
    assert "the sealed derivation masks are missing" in labels["mask_derivation_differences"][0]


def test_a_checked_run_that_is_gone_is_labels_changed(exported) -> None:
    export, path, _, run, _ = exported
    version = f"refined_keypoints_runs/{run}"
    shutil.rmtree(path / version)
    source = _source(export)
    assert source["status"] == "labels_changed"
    assert source["labels"]["mask_derivation_differences"] == [
        f"{version}: the run the mask-derivation check ran on at export (current) is not there now, "
        "so the check cannot be run again; a re-export would not find the run"
    ]
    assert source["mask_derivation"]["status_now"] is None


# --- records written before the attributes were recorded ------------------------


def test_an_earlier_record_of_a_run_that_is_not_mask_derived_is_still_checked(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    _as_written_before_the_attributes(export)
    assert _gate_attributes(export, RAW) == [("source_bindings", False, None)]
    source = _source(export)
    # The check ran again and gives the recorded answer; nothing else decides that answer.
    assert source["status"] == "unchanged"
    assert source["mask_derivation"]["attributes_recorded"] is False
    assert source["labels"]["mask_derivation_differences"] == []
    # No recorded schema to differ from, yet the check run again sees the change.
    _root(raw, "a")[RAW].attrs["schema_id"] = NATIVE_REVIEW_SCHEMA
    source = _source(export)
    assert source["status"] == "labels_changed"
    assert source["labels"]["attribute_differences"] == []
    assert "says unverifiable now; a re-export would refuse" in source["labels"]["mask_derivation_differences"][0]


def test_an_earlier_record_of_a_mask_derived_version_is_not_reported_unchanged(exported, capsys) -> None:
    export, path, result, run, _ = exported
    version = f"refined_keypoints_runs/{run}"
    _as_written_before_the_attributes(export)
    assert _gate_attributes(export, version) == []
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == 1
    assert "it is not known whether the version still names the masks" in capsys.readouterr().out
    source = _source(export)
    assert source["status"] == "labels_changed"
    assert source["mask_derivation"]["attributes_recorded"] is False
    assert source["mask_derivation"]["status_now"] == "current"
    assert source["labels"]["mask_derivation_differences"] == [
        f"{version}: the mask-derivation check says current now, as at export, and a re-export would pass "
        "it; but this record was written before the export recorded the attributes the check resolves on "
        "(schema_id, source_bindings, source_subject_mask_run), so it is not known whether the version "
        "still names the masks it named at export"
    ]
    # A corrected mask is reported as for a record that holds the attributes.
    _edit(path, result, 1, BODY)
    (difference,) = _source(export)["labels"]["mask_derivation_differences"]
    assert "says outdated now; a re-export would refuse" in difference and "roi 1 (frame 11" in difference


# --- no registry ------------------------------------------------------------------


def test_running_the_mask_derivation_check_imports_no_registry_or_labeling_module(exported) -> None:
    export, path, result, _, _ = exported
    _edit(path, result, 1, BODY)
    script = textwrap.dedent(
        """
        import json
        import sys

        from fisheye.utils import check_training_export_source_digests as check

        code = check.main(["--export", sys.argv[1], "--json"])
        loaded = sorted(name for name in sys.modules
                        if name.startswith(("fisheye.registry", "fisheye.labeling")) or name == "sqlite3")
        print(json.dumps({"code": code, "loaded": loaded}), file=sys.stderr)
        raise SystemExit(code)
        """
    )
    result = subprocess.run([sys.executable, "-c", script, str(export)], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    (source,) = json.loads(result.stdout)["sources"]
    assert source["mask_derivation"]["status_now"] == "outdated"
    assert json.loads(result.stderr.strip().splitlines()[-1]) == {"code": 1, "loaded": []}
